"""test after regress (F) and logit (chi2): numbers, layout, r(), refusals.

Independent check for the numbers: the coefficient covariance is rebuilt here with numpy (unadjusted s2 (X'X)^-1,
HC1 summed one observation at a time, one-way cluster sums, logit by iteratively reweighted least squares) and the
Wald statistic (Rb)'(R V R')^-1 (Rb) is formed from R written out by hand; nothing is shared with
engine/ose/commands/test.py. The layout comes from open-list packages UYWSDC (`test a b c d` after `reg, robust`)
and G1UYL0 (chi2 pair); the open case dv-UYWSDC is replayed by hand in docs/estimators/predict-test.md.
Data and names here are invented.
"""
import io
import os
import sys

import numpy as np
import pytest
from scipy import stats as SS

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "engine"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "harness"))

from ose import commands  # noqa: E402,F401
from ose.dataset import Dataset, Variable  # noqa: E402
from ose.dta import write_dta  # noqa: E402
from ose.errors import StataError, Unsupported  # noqa: E402
from ose.interp import Interp  # noqa: E402

N = 500


def data(n=N, seed=9, extra=0):
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    x2 = (rng.random(n) > 0.5).astype(float)
    g = rng.integers(1, 4, size=n).astype(float)
    cl = rng.integers(1, 26, size=n).astype(float)
    y = 0.5 * x1 - 0.3 * x2 + 0.4 * (g == 3) + rng.normal(size=n) * (1 + 0.5 * np.abs(x1))
    eta = 0.2 + 0.8 * x1 - 0.6 * x2 + 0.5 * (g == 2)
    b = (rng.random(n) < 1 / (1 + np.exp(-eta))).astype(float)
    d = dict(y=y, x1=x1, x2=x2, g=g, cl=cl, b=b)
    for j in range(extra):
        d[f"z{j + 1:02d}"] = rng.normal(size=n)
    return d


def write(tmp_path, d):
    write_dta(Dataset([Variable(k, "double", v) for k, v in d.items()]), str(tmp_path / "d.dta"))


def run(src, tmp_path):
    p = tmp_path / "t.do"
    p.write_text(src)
    out = io.StringIO()
    it = Interp(cwd=str(tmp_path), out=out)
    it.run_file(str(p))
    return it, out.getvalue()


def more(it, tmp_path, src):
    p = tmp_path / "more.do"
    p.write_text(src)
    it.run_file(str(p))


def block(out):
    """Output of the last `test` command: after its echo, up to the next prompt line."""
    lines = out.splitlines()
    start = max(i for i, ln in enumerate(lines) if ln.startswith(". test"))
    res = []
    for ln in lines[start + 1:]:
        if ln.startswith(". ") or ln.strip() == ".":
            break
        res.append(ln)
    return res


def X_of(d, names=("x1", "x2")):
    return np.column_stack([d[n] for n in names] + [np.ones(len(d["y"]))]).astype(float)


def ols_fit(y, X, kind, cl=None):
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ b
    n, k = X.shape
    bread = np.linalg.inv(X.T @ X)
    if kind == "ols":
        return b, bread * (e @ e) / (n - k), n - k
    if kind == "robust":
        meat = np.zeros((k, k))
        for i in range(n):
            meat += e[i] ** 2 * np.outer(X[i], X[i])
        return b, bread @ meat @ bread * n / (n - k), n - k
    groups = np.unique(cl)
    meat = np.zeros((k, k))
    for gr in groups:
        s = (X[cl == gr] * e[cl == gr][:, None]).sum(axis=0)
        meat += np.outer(s, s)
    G = len(groups)
    return b, bread @ meat @ bread * G / (G - 1) * (n - 1) / (n - k), G - 1


def irls(y, X, iters=200):
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        eta = X @ b
        p = 1 / (1 + np.exp(-eta))
        w = p * (1 - p)
        z = eta + (y - p) / w
        sw = np.sqrt(w)
        b = np.linalg.lstsq(X * sw[:, None], z * sw, rcond=None)[0]
    p = 1 / (1 + np.exp(-(X @ b)))
    w = p * (1 - p)
    return b, np.linalg.inv((X * w[:, None]).T @ X), p


def wald(b, V, R):
    R = np.atleast_2d(np.asarray(R, dtype=float))
    Rb = R @ b
    return float(Rb @ np.linalg.solve(R @ V @ R.T, Rb))


# --- regress -----------------------------------------------------------------

@pytest.mark.parametrize("opts,kind", [("", "ols"), (", robust", "robust"), (", cluster(cl)", "cluster")])
def test_joint_zero_test_matches_the_independent_wald_f(tmp_path, opts, kind):
    d = data()
    write(tmp_path, d)
    it, out = run(f"use d, clear\nreg y x1 x2{opts}\ntest x1 x2\n", tmp_path)
    b, V, df_r = ols_fit(d["y"], X_of(d), kind, d["cl"])
    F = wald(b, V, [[1, 0, 0], [0, 1, 0]]) / 2
    p = SS.f.sf(F, 2, df_r)
    assert it.r["F"] == pytest.approx(F, rel=1e-9) and it.r["p"] == pytest.approx(p, rel=1e-8)
    assert (it.r["df"], it.r["df_r"], it.r["drop"]) == (2.0, float(df_r), 0.0)
    assert block(out)[:6] == ["", " ( 1)  x1 = 0", " ( 2)  x2 = 0", "", f"       F(  2,{df_r:6d}) ={F:8.2f}",
                              f"            Prob > F ={p:10.4f}"]
    if kind == "cluster":
        assert df_r == 24                  # clusters minus one, not N - k


def test_equality_prints_terms_in_model_column_order(tmp_path):
    d = data()
    write(tmp_path, d)
    it, out = run("use d, clear\nreg y x1 x2, robust\ntest x1 = x2\n", tmp_path)
    b, V, df_r = ols_fit(d["y"], X_of(d), "robust")
    F = wald(b, V, [[1, -1, 0]])
    assert block(out)[1] == " ( 1)  x1 - x2 = 0"
    assert it.r["F"] == pytest.approx(F, rel=1e-9)
    _, out = run("use d, clear\nreg y x1 x2, robust\ntest x2 = x1\n", tmp_path)
    assert block(out)[1] == " ( 1)  - x1 + x2 = 0"          # as the census prints `- b + a = 0` when b comes first


def test_single_zero_constraint_factor_level_and_constant(tmp_path):
    d = data()
    write(tmp_path, d)
    it, out = run("use d, clear\nreg y x1 x2 i.g, robust\ntest 3.g\n", tmp_path)
    X = X_of(d, ("x1", "x2"))
    X = np.column_stack([d["x1"], d["x2"], d["g"] == 2, d["g"] == 3, np.ones(N)]).astype(float)
    b, V, df_r = ols_fit(d["y"], X, "robust")
    assert block(out)[1] == " ( 1)  3.g = 0"
    assert it.r["F"] == pytest.approx(wald(b, V, [[0, 0, 0, 1, 0]]), rel=1e-9)
    assert it.r["F"] == pytest.approx((b[3] / np.sqrt(V[3, 3])) ** 2, rel=1e-9)        # one constraint: F = t^2
    _, out = run("use d, clear\nreg y x1 x2 i.g, robust\ntest _cons = 0\ntest 2.g 3.g\n", tmp_path)
    assert block(out)[1:3] == [" ( 1)  2.g = 0", " ( 2)  3.g = 0"]


def test_abbreviated_or_absent_names_refuse(tmp_path):
    # No log shows how test resolves an abbreviation, so only the name the model prints runs.
    d = data(extra=1)
    write(tmp_path, d)
    it, out = run("use d, clear\nreg y x1 z01\ntest z01\n", tmp_path)
    assert block(out)[1] == " ( 1)  z01 = 0"
    for text in ("test z0", "test x2", "test x1 = z0"):
        with pytest.raises(Unsupported, match="exactly as the model prints it"):
            more(it, tmp_path, text + "\n")


def test_a_statistic_of_100000_or_more_refuses(tmp_path):
    # Census F and chi2 lines show at most four integer digits; a wider value has no witnessed format.
    # (regress itself refuses data this tight, so the fit's variance is scaled down by hand.)
    write(tmp_path, data())
    for fit in ("reg y x1 x2", "logit b x1 x2, nolog"):
        it, _ = run(f"use d, clear\n{fit}\n", tmp_path)
        it.e["V"] = np.asarray(it.e["V"]) * 1e-9
        with pytest.raises(Unsupported, match="100000 or more"):
            more(it, tmp_path, "test x1\n")


def test_real_weighted_regress_fits_refuse(tmp_path):
    # A real fit that sets e(wtype): `regress [pweight], robust` with sampling weights.
    write(tmp_path, data())
    for fit in ("reg y x1 x2 [pweight=cl], robust",):
        it, _ = run(f"use d, clear\n{fit}\n", tmp_path)
        assert it.e.get("wtype")
        with pytest.raises(Unsupported, match="weighted fit"):
            more(it, tmp_path, "test x1\n")


def test_ten_constraints_use_the_two_digit_numbering(tmp_path):
    d = data(extra=11)
    write(tmp_path, d)
    names = [f"z{j:02d}" for j in range(1, 12)]
    it, out = run(f"use d, clear\nreg y {' '.join(names)}, robust\ntest {' '.join(names)}\n", tmp_path)
    lines = block(out)
    assert lines[1] == " ( 1)  z01 = 0" and lines[10] == " (10)  z10 = 0" and lines[11] == " (11)  z11 = 0"
    assert it.r["df"] == 11.0
    assert sum(ln.startswith("       F( 11,") for ln in lines) == 1


# --- logit -------------------------------------------------------------------

@pytest.mark.parametrize("opts", ["", "vce(robust)", "vce(cluster cl)"])
def test_logit_chi2_matches_the_independent_wald(tmp_path, opts):
    d = data()
    write(tmp_path, d)
    it, out = run(f"use d, clear\nlogit b x1 x2, {opts} nolog\ntest x1 = x2\ntest x1 x2\n", tmp_path)
    X = X_of(d)
    b, V, p = irls(d["b"], X)
    if "robust" in opts or "cluster" in opts:
        codes = np.arange(N) if "robust" in opts else np.unique(d["cl"], return_inverse=True)[1]
        G = codes.max() + 1
        U = np.zeros((G, 3))
        np.add.at(U, codes, X * (d["b"] - p)[:, None])
        V = G / (G - 1) * V @ (U.T @ U) @ V
    chi2 = wald(b, V, [[1, 0, 0], [0, 1, 0]])
    assert it.r["chi2"] == pytest.approx(chi2, rel=1e-6)
    assert it.r["p"] == pytest.approx(SS.chi2.sf(chi2, 2), rel=1e-6, abs=1e-12)
    assert (it.r["df"], it.r["drop"]) == (2.0, 0.0) and "F" not in it.r
    lines = block(out)
    assert lines[1:3] == [" ( 1)  x1 = 0", " ( 2)  x2 = 0"]
    assert lines[4] == f"           chi2(  2) ={chi2:8.2f}"
    assert lines[5] == f"         Prob > chi2 ={SS.chi2.sf(chi2, 2):10.4f}"
    assert lines[5].replace(f"{SS.chi2.sf(chi2, 2):10.4f}", "    0.0000") == "         Prob > chi2 =    0.0000"
    assert lines[4][:20] == "           chi2(  2)"   # layout of the G1UYL0 log
    eq = wald(b, V, [[1, -1, 0]])
    _, out = run(f"use d, clear\nlogit b x1 x2, {opts} nolog\ntest x1 = x2\n", tmp_path)
    assert block(out)[1] == " ( 1)  x1 - x2 = 0" and block(out)[3] == f"           chi2(  1) ={eq:8.2f}"


def test_sums_on_both_sides_are_one_restriction_in_model_column_order(tmp_path):
    """YVFD9A Covidrisk_appendix: `test a + ab = c + cb` after reg, robust prints lhs - rhs in e(b) order and the
    F(1, df_r) pair; the F is rebuilt here from R written by hand."""
    d = data()
    write(tmp_path, d)
    X = np.column_stack([d["x1"], d["x2"], d["g"] == 2, d["g"] == 3, np.ones(N)]).astype(float)
    b, V, df_r = ols_fit(d["y"], X, "robust")
    it, out = run("use d, clear\nreg y x1 x2 i.g, robust\ntest x1 + 2.g = x2 + 3.g\n", tmp_path)
    F = wald(b, V, [[1, -1, 1, -1, 0]])
    assert block(out)[:5] == ["", " ( 1)  x1 - x2 + 2.g - 3.g = 0", "", f"       F(  1,{df_r:6d}) ={F:8.2f}",
                              f"            Prob > F ={SS.f.sf(F, 1, df_r):10.4f}"]
    assert it.r["F"] == pytest.approx(F, rel=1e-9) and it.r["df"] == 1.0
    _, out = run("use d, clear\nreg y x1 x2 i.g, robust\ntest x2 + 3.g = x1 + 2.g\n", tmp_path)
    assert block(out)[1] == " ( 1)  - x1 + x2 - 2.g + 3.g = 0"      # first term negative when it comes from the rhs
    it, out = run("use d, clear\nreg y x1 x2 i.g, robust\ntest x1 - x2 = 0\n", tmp_path)
    assert block(out)[1] == " ( 1)  x1 - x2 = 0"
    assert it.r["F"] == pytest.approx(wald(b, V, [[1, -1, 0, 0, 0]]), rel=1e-9)


@pytest.mark.parametrize("text", [
    "x1 + x1 = x2", "x1 - x1 = 0", "x1 + x2 = x2", "x1 + 2 = x2", "0 = x1 + x2", "x1 + x2 = 1", "x1 x2 = 3.g",
    "x1 + nosuchvar = x2", "x1 + 2*x2 = 3.g", "x1 + x2 = x2 = 0",
])
def test_linear_restrictions_outside_the_witness_refuse(tmp_path, text):
    write(tmp_path, data())
    with pytest.raises(Unsupported):
        run(f"use d, clear\nreg y x1 x2 i.g\ntest {text}\n", tmp_path)


# --- refusals ----------------------------------------------------------------

@pytest.mark.parametrize("text", [
    "x1 x2, accumulate", "x1 = x2 = 0", "x1 = 1", "x1 = 0.0", "2*x1 = x2", "_b[x1] = 0",
    "(x1) (x2)", "[b]x1 = 0", "x1 x2 = 0", "0 = x1", "x1 x1", "x1 = x1", "4.g", "g", "nosuchvar", "1.x1",
    "x1 == x2", "",
])
def test_unbuilt_forms_refuse(tmp_path, text):
    write(tmp_path, data())
    with pytest.raises(Unsupported):
        run(f"use d, clear\nreg y x1 x2 i.g\ntest {text}\n", tmp_path)


def test_collinear_or_omitted_constraints_refuse(tmp_path):
    d = data()
    d["x3"] = 2 * d["x1"]
    write(tmp_path, d)
    # constraints x1 and (x1 - x1/2*...) cannot be built from names; a singular R V R' arrives with a fixed V
    it, _ = run("use d, clear\nreg y x1 x2\n", tmp_path)
    it.e["V"] = it.e["V"].copy()
    it.e["V"][1, :] = it.e["V"][0, :]
    it.e["V"][:, 1] = it.e["V"][:, 0]
    with pytest.raises(Unsupported, match="collinear"):
        more(it, tmp_path, "test x1 x2")
    it, _ = run("use d, clear\nlogit b x1 x2 i.g, nolog\n", tmp_path)
    it.e["_cols"][0].omitted = True
    with pytest.raises(Unsupported, match="omitted"):
        more(it, tmp_path, "test x1")


def test_weighted_fits_and_other_estimators_refuse_and_no_fit_is_301(tmp_path):
    write(tmp_path, data())
    with pytest.raises(StataError) as exc:
        run("use d, clear\ntest x1\n", tmp_path)
    assert exc.value.rc == 301 and not isinstance(exc.value, Unsupported)
    it, _ = run("use d, clear\nreg y x1 x2, robust\n", tmp_path)
    for wtype in ("aweight", "pweight"):
        it.e["wtype"] = wtype
        with pytest.raises(Unsupported, match="weighted fit"):
            more(it, tmp_path, "test x1")
    it.e.pop("wtype")
    it.e["cmd"] = "xtreg"
    with pytest.raises(Unsupported, match="only after regress and logit"):
        more(it, tmp_path, "test x1")


def test_logit_weighted_fit_refuses(tmp_path):
    write(tmp_path, data())
    it, _ = run("use d, clear\nlogit b x1 x2, nolog\n", tmp_path)
    it.e["wtype"] = "pweight"
    with pytest.raises(Unsupported, match="weighted fit"):
        more(it, tmp_path, "test x1")


def test_testparm_still_runs_beside_test(tmp_path):
    write(tmp_path, data())
    it, out = run("use d, clear\nreg y x1 x2, robust\ntestparm x1 x2\ntest x1 x2\n", tmp_path)
    assert it.r["df"] == 2.0 and "F" in it.r
