"""predict after regress (xb, residuals) and logit (pr, xb): values, notes, refusals.

Independent check for the numbers: least squares by numpy lstsq, and logit by iteratively reweighted least squares
written here (no shared code with engine/ose/commands/predict.py, regress.py or logit.py). The layout comes from
the authors' logs of open-list packages UYWSDC (`predict ..., residuals` then the missing-values note) and
G1UYL0 (`predict phat` after logit); the open case dv-UYWSDC is replayed by hand in docs/estimators/predict-test.md.
Data and names here are invented.
"""
import io
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "engine"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "harness"))

from ose import commands  # noqa: E402,F401
from ose.dataset import Dataset, Variable  # noqa: E402
from ose.dta import write_dta  # noqa: E402
from ose.errors import StataError, Unsupported  # noqa: E402
from ose.interp import Interp  # noqa: E402
from ose.missing import SYSMISS  # noqa: E402

N = 400


def data(n=N, seed=5):
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    x2 = (rng.random(n) > 0.5).astype(float)
    g = rng.integers(1, 4, size=n).astype(float)
    cl = rng.integers(1, 31, size=n).astype(float)
    y = 0.5 * x1 - 0.3 * x2 + 0.4 * (g == 3) + rng.normal(size=n)
    eta = 0.2 + 0.8 * x1 - 0.6 * x2 + 0.5 * (g == 2)
    b = (rng.random(n) < 1 / (1 + np.exp(-eta))).astype(float)
    return dict(y=y, x1=x1, x2=x2, g=g, cl=cl, b=b)


def write(tmp_path, d):
    write_dta(Dataset([Variable(k, "double", v) for k, v in d.items()]), str(tmp_path / "d.dta"))


def run(src, tmp_path):
    p = tmp_path / "t.do"
    p.write_text(src)
    out = io.StringIO()
    it = Interp(cwd=str(tmp_path), out=out)
    it.run_file(str(p))
    return it, out.getvalue()


def notes(out):
    """The output lines of the last `predict` command: after its echo, up to the next prompt line."""
    lines = out.splitlines()
    start = max(i for i, ln in enumerate(lines) if ln.startswith(". predict"))
    res = []
    for ln in lines[start + 1:]:
        if ln.startswith(".") and ln.strip() in (".", ". ") or ln.startswith(". "):
            break
        res.append(ln)
    while res and not res[-1].strip():
        res.pop()
    return res


def col(it, name):
    return it.ds.var(name).data


def ols(y, X):
    return np.linalg.lstsq(X, y, rcond=None)[0]


def irls(y, X, iters=200):
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        eta = X @ b
        p = 1 / (1 + np.exp(-eta))
        w = p * (1 - p)
        z = eta + (y - p) / w
        sw = np.sqrt(w)
        b = np.linalg.lstsq(X * sw[:, None], z * sw, rcond=None)[0]
    return b


def design(d):
    return np.column_stack([d["x1"], d["x2"], d["g"] == 2, d["g"] == 3, np.ones(len(d["y"]))]).astype(float)


# --- regress -----------------------------------------------------------------

def test_default_after_regress_is_xb_with_its_note_and_float_storage(tmp_path):
    d = data()
    write(tmp_path, d)
    it, out = run("use d, clear\nreg y x1 x2 i.g\npredict yhat\n", tmp_path)
    b = ols(d["y"], design(d))
    assert notes(out) == ["(option xb assumed; fitted values)"]
    v = it.ds.var("yhat")
    assert v.type == "float" and v.label == "Linear prediction"
    np.testing.assert_allclose(v.data, design(d) @ b, rtol=2e-7, atol=1e-7)
    assert not np.array_equal(v.data, design(d) @ b)       # stored as float, not kept in double


def test_residuals_equal_y_minus_xb_for_robust_and_cluster_fits(tmp_path):
    d = data()
    write(tmp_path, d)
    b = ols(d["y"], design(d))
    for opts in ("", ", robust", ", cluster(cl)"):
        it, out = run(f"use d, clear\nreg y x1 x2 i.g{opts}\npredict double e, residuals\n", tmp_path)
        np.testing.assert_allclose(col(it, "e"), d["y"] - design(d) @ b, rtol=1e-10, atol=1e-12)
        assert notes(out) == []


@pytest.mark.parametrize("spelling", ["r", "re", "res", "resid", "residuals"])
def test_residuals_abbreviations_and_type_keyword(tmp_path, spelling):
    d = data()
    write(tmp_path, d)
    it, out = run(f"use d, clear\nreg y x1 x2, robust\npredict double e, {spelling}\n", tmp_path)
    b = ols(d["y"], np.column_stack([d["x1"], d["x2"], np.ones(N)]))
    assert it.ds.var("e").type == "double"
    np.testing.assert_allclose(col(it, "e"), d["y"] - np.column_stack([d["x1"], d["x2"], np.ones(N)]) @ b, atol=1e-12)
    assert notes(out) == []                                   # nothing missing, no note


def test_missing_regressor_gives_a_missing_value_note_with_its_plural(tmp_path):
    d = data()
    d["x1"][[3, 9, 40]] = SYSMISS
    write(tmp_path, d)
    it, out = run("use d, clear\nreg y x1 x2\npredict e, residuals\npredict yhat\n", tmp_path)
    lines = out.splitlines()
    assert lines.count("(3 missing values generated)") == 2
    assert np.all(col(it, "e")[[3, 9, 40]] >= SYSMISS) and np.all(col(it, "yhat")[[3, 9, 40]] >= SYSMISS)
    d["x1"][[9, 40]] = 0.5
    write(tmp_path, d)
    _, out = run("use d, clear\nreg y x1 x2\npredict yhat\n", tmp_path)
    assert "(1 missing value generated)" in out.splitlines()


def test_missing_outcome_gives_missing_residual_but_a_fitted_value(tmp_path):
    d = data()
    d["y"][[0, 1]] = SYSMISS
    write(tmp_path, d)
    it, out = run("use d, clear\nreg y x1 x2\npredict e, residuals\npredict xb2, xb\n", tmp_path)
    assert out.splitlines().count("(2 missing values generated)") == 1
    assert np.all(col(it, "e")[[0, 1]] >= SYSMISS) and np.all(col(it, "xb2")[[0, 1]] < SYSMISS)


def test_out_of_sample_rows_get_values_and_if_in_limit_them(tmp_path):
    d = data()
    write(tmp_path, d)
    it, out = run("use d, clear\nreg y x1 x2 if x1 > 0\npredict yhat\npredict e, residuals\n"
                  "predict y2 if e(sample)\npredict y3 in 1/10\n", tmp_path)
    ins = d["x1"] > 0
    b = ols(d["y"][ins], np.column_stack([d["x1"][ins], d["x2"][ins], np.ones(ins.sum())]))
    xb = np.column_stack([d["x1"], d["x2"], np.ones(N)]) @ b
    np.testing.assert_allclose(col(it, "yhat"), xb, rtol=2e-7, atol=1e-7)             # outside the sample too
    np.testing.assert_allclose(col(it, "e"), d["y"] - xb, rtol=1e-6, atol=1e-6)
    y2 = col(it, "y2")
    assert np.all(y2[~ins] >= SYSMISS) and np.all(y2[ins] < SYSMISS)
    assert out.splitlines().count(f"({int((~ins).sum())} missing values generated)") == 1   # the `if e(sample)` call
    y3 = col(it, "y3")
    assert np.all(y3[:10] < SYSMISS) and np.all(y3[10:] >= SYSMISS)
    assert f"({N - 10} missing values generated)" in out.splitlines()


def test_regress_refuses_other_statistics_and_options(tmp_path):
    write(tmp_path, data())
    for opt in ("stdp", "cooksd", "score", "rstandard", "pr", "xb residuals", "xb(1)"):
        with pytest.raises(Unsupported):
            run(f"use d, clear\nreg y x1 x2\npredict z, {opt}\n", tmp_path)


def test_predict_errors_and_scope(tmp_path):
    write(tmp_path, data())
    with pytest.raises(StataError) as exc:
        run("use d, clear\npredict z\n", tmp_path)
    assert exc.value.rc == 301
    with pytest.raises(StataError) as exc:
        run("use d, clear\nreg y x1\npredict x2\n", tmp_path)
    assert exc.value.rc == 110
    with pytest.raises(StataError) as exc:
        run("use d, clear\nreg y x1\npredict float int z\n", tmp_path)
    assert exc.value.rc == 198 and not isinstance(exc.value, Unsupported)
    with pytest.raises(Unsupported):
        run("use d, clear\nreg y x1\npredict byte z\n", tmp_path)
    with pytest.raises(Unsupported):
        run("use d, clear\nreg y x1\npredict z [pweight=x2]\n", tmp_path)


def test_residual_label_is_not_readable_until_a_log_shows_it(tmp_path):
    write(tmp_path, data())
    it, _ = run("use d, clear\nreg y x1\npredict e, residuals\n", tmp_path)
    with pytest.raises(Unsupported):
        it.ds.var("e").label


# --- refusals tied to the fit ------------------------------------------------

def test_weighted_fits_refuse(tmp_path):
    # Analytic weights with clustering set e(wtype); a weighted `regress [pweight], robust` fit sets it the same way.
    write(tmp_path, data())
    it, _ = run("use d, clear\nreg y x1 x2, robust\n", tmp_path)
    for wtype in ("aweight", "pweight"):
        it.e["wtype"] = wtype
        with pytest.raises(Unsupported, match="weighted fit"):
            _exec(it, tmp_path, "predict z")
    it.e.pop("wtype")
    _exec(it, tmp_path, "predict z")                  # the same fit, unweighted, runs
    assert "z" in it.ds.names()


def _exec(it, tmp_path, src):
    p = tmp_path / "more.do"
    p.write_text(src)
    it.run_file(str(p))


def test_changed_regressors_rows_or_factor_levels_refuse(tmp_path):
    write(tmp_path, data())
    with pytest.raises(Unsupported, match="changed"):
        run("use d, clear\nreg y x1 x2\nreplace x1 = x1 + 1\npredict z\n", tmp_path)
    with pytest.raises(Unsupported, match="rows changed"):
        run("use d, clear\nreg y x1 x2\nkeep if x2 == 1\npredict z\n", tmp_path)
    with pytest.raises(Unsupported, match="absent from the estimation sample"):
        run("use d, clear\nreg y x1 i.g if g < 3\npredict z\n", tmp_path)
    # a variable that is not in the model may change freely
    it, _ = run("use d, clear\nreg y x1 x2\nreplace g = 9\npredict z\n", tmp_path)
    assert "z" in it.ds.names()


def test_other_estimators_refuse(tmp_path):
    write(tmp_path, data())
    it, _ = run("use d, clear\nreg y x1 x2\n", tmp_path)
    it.e["cmd"] = "xtreg"
    with pytest.raises(Unsupported, match="only after regress and logit"):
        _exec(it, tmp_path, "predict z")


# --- logit -------------------------------------------------------------------

def test_default_after_logit_is_pr_with_its_note_and_matches_irls(tmp_path):
    d = data()
    write(tmp_path, d)
    it, out = run("use d, clear\nlogit b x1 x2 i.g, nolog\npredict phat\n", tmp_path)
    X = design(d)
    p = 1 / (1 + np.exp(-(X @ irls(d["b"], X))))
    assert notes(out) == ["(option pr assumed; Pr(b))"]
    v = it.ds.var("phat")
    assert v.type == "float" and v.label == "Pr(b)"
    np.testing.assert_allclose(v.data, p, rtol=1e-6, atol=1e-8)


def test_logit_explicit_pr_and_xb_print_no_assumed_note(tmp_path):
    d = data()
    write(tmp_path, d)
    it, out = run("use d, clear\nlogit b x1 x2, vce(cluster cl) nolog\npredict double p, pr\npredict double z, xb\n", tmp_path)
    X = np.column_stack([d["x1"], d["x2"], np.ones(N)])
    b = irls(d["b"], X)
    assert "assumed" not in out
    np.testing.assert_allclose(col(it, "z"), X @ b, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(col(it, "p"), 1 / (1 + np.exp(-(X @ b))), rtol=1e-9, atol=1e-10)
    assert it.ds.var("z").label == "Linear prediction"


def test_logit_robust_missing_and_out_of_sample(tmp_path):
    d = data()
    d["x1"][[2, 3]] = SYSMISS
    write(tmp_path, d)
    it, out = run("use d, clear\nlogit b x1 x2 if x1 > -0.5, robust nolog\npredict p\n", tmp_path)
    lines = out.splitlines()
    assert notes(out) == ["(option pr assumed; Pr(b))", "(2 missing values generated)"]
    p = col(it, "p")
    assert np.all(p[[2, 3]] >= SYSMISS) and np.all(p[(d["x1"] <= -0.5)][:5] < SYSMISS)      # rows outside the fit get values


def test_logit_refuses_residuals_and_other_statistics(tmp_path):
    write(tmp_path, data())
    for opt in ("residuals", "deviance", "stdp", "score", "pearson"):
        with pytest.raises(Unsupported):
            run(f"use d, clear\nlogit b x1 x2, nolog\npredict z, {opt}\n", tmp_path)


def test_real_weighted_regress_fits_refuse(tmp_path):
    # A real fit that sets e(wtype): `regress [pweight], robust` with sampling weights.
    write(tmp_path, data())
    for fit in ("reg y x1 x2 [pweight=cl], robust",):
        it, _ = run(f"use d, clear\n{fit}\n", tmp_path)
        assert it.e.get("wtype")
        with pytest.raises(Unsupported, match="weighted fit"):
            _exec(it, tmp_path, "predict z")
        assert not it.ds.has("z")


def test_an_abbreviated_predict_is_not_predict(tmp_path):
    # No census log abbreviates predict (0 of 158 logs that run it), so `pred` is not taken as predict.
    from ose.interp import lookup
    assert lookup("predict") is not None
    assert lookup("pred") is None and lookup("predic") is None
