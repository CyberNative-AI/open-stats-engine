"""survwgt rake over one margin, and regress with [pweight], robust, on invented data."""
import io
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "engine"))

from ose import commands  # noqa: E402,F401
from ose import missing as M  # noqa: E402
from ose.commands.survwgt import rake_one_margin  # noqa: E402
from ose.dataset import Dataset, Variable  # noqa: E402
from ose.errors import StataError, Unsupported  # noqa: E402
from ose.interp import Interp  # noqa: E402


def col(name, kind, values):
    return Variable(name, kind, np.array(values, dtype=np.float64))


def session(*columns):
    out = io.StringIO()
    it = Interp(cwd=".", out=out)
    it.ds = Dataset(list(columns))
    return it, out


def ipf(base, categories, totals, passes):
    """Generic iterative proportional fitting over a list of margins, written independently of the engine:
    each pass scales the weights so every margin's category sums hit their totals."""
    w = base.astype(float).copy()
    for _ in range(passes):
        for cats, tot in zip(categories, totals):
            for c, target in tot.items():
                hit = cats == c
                w[hit] *= target / w[hit].sum()
    return w


CATS = np.array([1, 1, 1, 2, 2, 3, 3, 3, 3, 3], dtype=float)
TOTS = {1: 40.0, 2: 25.0, 3: 85.0}
TOT_COL = np.array([TOTS[int(c)] for c in CATS])


def test_one_margin_is_post_stratification_and_one_ipf_pass(tmp_path):
    it, out = session(col("w", "byte", [1] * 10), col("g", "byte", CATS), col("t", "float", TOT_COL))
    it.dispatch("survwgt rake w, by(g) totvars(t) generate(nw)")
    got = it.ds.find("nw").data
    assert out.getvalue() == ""
    post = np.array([TOTS[int(c)] / (CATS == c).sum() for c in CATS])
    assert np.allclose(got, post, rtol=1e-15, atol=0)
    one = ipf(np.ones(10), [CATS], [TOTS], 1)
    two = ipf(np.ones(10), [CATS], [TOTS], 2)
    assert np.allclose(got, one, rtol=1e-15, atol=0)
    assert np.array_equal(one, two)                  # a second pass changes nothing: converged after one
    for c, target in TOTS.items():
        assert abs(got[CATS == c].sum() - target) < 1e-12


def test_unequal_base_weights_keep_their_ratios(tmp_path):
    base = np.array([1, 2, 3, 1, 3, 1, 1, 2, 2, 4], dtype=float)
    it, _ = session(col("w", "byte", base), col("g", "byte", CATS), col("t", "float", TOT_COL))
    it.dispatch("survwgt rake w, by(g) totvars(t) generate(nw)")
    got = it.ds.find("nw").data
    assert np.allclose(got, ipf(base, [CATS], [TOTS], 1), rtol=1e-15, atol=0)
    assert np.allclose(got[:3] / got[0], base[:3] / base[0], rtol=1e-14)


def test_new_variable_is_a_double_and_missing_category_gets_a_missing_weight(tmp_path):
    cats = CATS.copy()
    cats[0] = M.SYSMISS
    it, _ = session(col("w", "byte", [1] * 10), col("g", "byte", cats), col("t", "float", TOT_COL))
    it.dispatch("survwgt rake w, by(g) totvars(t) generate(nw)")
    var = it.ds.find("nw")
    assert var.type == "double"
    assert M.is_missing(var.data[:1]).all()
    assert np.allclose(var.data[1:3], 40.0 / 2)      # the group of two rows now holds rows 2 and 3 only


@pytest.mark.parametrize("line", [
    "survwgt rake w, by(g h) totvars(t u) generate(nw)",       # more than one raking dimension
    "survwgt rake w, by(g h) totvars(t) generate(nw)",
    "survwgt poststratify w, by(g) totvars(t) generate(nw)",   # other subcommands
    "survwgt rake w, by(g) totvars(t) generate(nw) tol(0.01)",  # options outside the log
    "survwgt rake w if g==1, by(g) totvars(t) generate(nw)",
    "survwgt rake w w, by(g) totvars(t) generate(nw)",
])
def test_unwitnessed_forms_refuse_and_leave_no_variable(line):
    it, _ = session(col("w", "byte", [1] * 10), col("g", "byte", CATS), col("h", "byte", CATS), col("t", "float", TOT_COL),
                    col("u", "float", TOT_COL))
    with pytest.raises(Unsupported):
        it.dispatch(line)
    assert not it.ds.has("nw")


def test_totals_that_differ_inside_a_category_refuse():
    totals = TOT_COL.copy()
    totals[1] += 1
    it, _ = session(col("w", "byte", [1] * 10), col("g", "byte", CATS), col("t", "float", totals))
    with pytest.raises(Unsupported, match="differ or are missing"):
        it.dispatch("survwgt rake w, by(g) totvars(t) generate(nw)")
    assert not it.ds.has("nw")


def test_required_options_and_existing_name():
    it, _ = session(col("w", "byte", [1] * 10), col("g", "byte", CATS), col("t", "float", TOT_COL), col("nw", "byte", [1] * 10))
    with pytest.raises(StataError):
        it.dispatch("survwgt rake w, by(g) totvars(t)")
    with pytest.raises(StataError, match="already defined"):
        it.dispatch("survwgt rake w, by(g) totvars(t) generate(nw)")


def test_rake_function_directly_refuses_a_zero_base_sum():
    with pytest.raises(Unsupported, match="sum to zero"):
        rake_one_margin(np.zeros(2), np.array([1.0, 1.0]), np.array([5.0, 5.0]))


# --- regress [pweight], robust --------------------------------------------------------------------------------

def _data(n=40, seed=3):
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    x2 = rng.integers(0, 2, size=n).astype(float)
    w = rng.uniform(0.4, 3.0, size=n)
    y = 1.5 + 0.8 * x1 - 0.6 * x2 + rng.normal(size=n)
    return y, x1, x2, w


def _reference(y, x1, x2, w):
    """Weighted least squares with the HC1 sandwich, written from the textbook formulas (no engine code)."""
    X = np.column_stack([x1, x2, np.ones(len(y))])
    n, k = X.shape
    beta = np.linalg.solve(X.T @ (w[:, None] * X), X.T @ (w * y))
    res = y - X @ beta
    bread = np.linalg.inv(X.T @ (w[:, None] * X))
    meat = sum((w[i] * res[i]) ** 2 * np.outer(X[i], X[i]) for i in range(n))
    V = n / (n - k) * bread @ meat @ bread
    rss = float(np.sum(w * res ** 2))
    tss = float(np.sum(w * (y - np.sum(w * y) / np.sum(w)) ** 2))
    return beta, V, 1 - rss / tss, float(np.sqrt(rss * n / np.sum(w) / (n - k)))


def test_regress_pweight_robust_matches_the_textbook_formulas():
    y, x1, x2, w = _data()
    it, out = session(col("y", "double", y), col("x1", "double", x1), col("x2", "double", x2), col("w", "double", w))
    it.dispatch("regress y x1 x2 [pweight=w], robust")
    beta, V, r2, rmse = _reference(y, x1, x2, w)
    text = out.getvalue().splitlines()
    assert text[0] == f"(sum of wgt is {w.sum():12.4e})"
    assert np.allclose(it.e["_b"], beta, rtol=1e-11, atol=1e-13)
    assert np.allclose(it.e["V"], V, rtol=1e-10, atol=1e-14)
    assert abs(it.e["r2"] - r2) < 1e-12 and abs(it.e["rmse"] - rmse) < 1e-12
    assert it.e["wtype"] == "pweight" and it.e["N"] == 40
    F = float(beta[:2] @ np.linalg.solve(V[:2, :2], beta[:2]) / 2)
    assert abs(it.e["F"] - F) < 1e-9 * max(1.0, F)


def test_regress_pweight_scaling_the_weights_changes_only_the_root_mse_via_normalisation():
    y, x1, x2, w = _data()
    runs = []
    for scale in (1.0, 7.5):
        it, _ = session(col("y", "double", y), col("x1", "double", x1), col("x2", "double", x2),
                        col("w", "double", w * scale))
        it.dispatch("regress y x1 x2 [pweight=w], robust")
        runs.append(it.e)
    assert np.allclose(runs[0]["_b"], runs[1]["_b"], rtol=1e-12)
    assert np.allclose(runs[0]["V"], runs[1]["V"], rtol=1e-11)
    assert abs(runs[0]["rmse"] - runs[1]["rmse"]) < 1e-12      # normalised to sum N, so scale-free


def _scaled_sums(y, x1, x2, w):
    """Residual and total sums of squares with the weights scaled to total N (no engine code)."""
    X = np.column_stack([x1, x2, np.ones(len(y))])
    wn = w * len(y) / w.sum()
    beta = np.linalg.solve(X.T @ (wn[:, None] * X), X.T @ (wn * y))
    res = y - X @ beta
    return float(np.sum(wn * res ** 2)), float(np.sum(wn * (y - np.sum(wn * y) / len(y)) ** 2))


def test_regress_pweight_stores_scaled_sums_and_the_gaussian_log_likelihoods():
    y, x1, x2, w = _data()
    rss, tss = _scaled_sums(y, x1, x2, w)
    n = len(y)
    gauss = lambda ss: -n / 2 * (1 + np.log(2 * np.pi) + np.log(ss / n))
    for scale in (1.0, 7.5):
        it, _ = session(col("y", "double", y), col("x1", "double", x1), col("x2", "double", x2),
                        col("w", "double", w * scale))
        it.dispatch("regress y x1 x2 [pweight=w], robust")
        e = it.e
        assert abs(e["rss"] / rss - 1) < 1e-12 and abs(e["mss"] / (tss - rss) - 1) < 1e-12
        assert abs(e["rmse"] ** 2 * e["df_r"] / e["rss"] - 1) < 1e-12      # the identity every K9JONG block shows
        assert abs(e["ll"] / gauss(rss) - 1) < 1e-12 and abs(e["ll_0"] / gauss(tss) - 1) < 1e-12
        assert "_unpinned" not in e
    # The same numbers through the readers other commands use.
    it.dispatch("scalar d = e(ll) - e(ll_0)")
    assert abs(it.scalars["d"] - (gauss(rss) - gauss(tss))) < 1e-9


def test_regress_pweight_without_an_option_is_the_robust_fit():
    y, x1, x2, w = _data()
    cols = (col("y", "double", y), col("x1", "double", x1), col("x2", "double", x2), col("w", "double", w))
    fits = []
    for line in ("regress y x1 x2 [pweight=w]", "regress y x1 x2 [pw=w], robust"):
        it, out = session(*cols)
        it.dispatch(line)
        fits.append((out.getvalue(), it.e))
    assert fits[0][0] == fits[1][0]
    assert fits[0][1]["vce"] == "robust" and fits[0][1]["vcetype"] == "Robust"
    assert np.array_equal(fits[0][1]["V"], fits[1][1]["V"]) and fits[0][1]["ll"] == fits[1][1]["ll"]


@pytest.mark.parametrize("line", [
    "regress y x1 [pweight=w], cluster(x2)",
    "regress y x1 [fweight=w], robust",
    "regress y x1 [iweight=w], robust",
])
def test_other_weight_forms_still_refuse(line):
    y, x1, x2, w = _data()
    it, _ = session(col("y", "double", y), col("x1", "double", x1), col("x2", "double", x2), col("w", "double", w))
    with pytest.raises(Unsupported):
        it.dispatch(line)


def test_missing_weights_leave_the_sample_and_estimates_after_it_refuse_weighted_models():
    y, x1, x2, w = _data()
    w[:3] = M.SYSMISS
    it, out = session(col("y", "double", y), col("x1", "double", x1), col("x2", "double", x2), col("w", "double", w))
    it.dispatch("regress y x1 x2 [pweight=w], robust")
    assert it.e["N"] == 37
    assert it.e["wtype"] == "pweight"
    with pytest.raises(Unsupported):
        it.dispatch("testparm x1")
