"""logit: numbers against an independent IRLS, the step rule, layout, refusals, and the authors' real blocks.

Independent check for the numbers: iteratively reweighted least squares (weighted `lstsq` per iteration,
the covariance from the final weighted cross-product) written here, sharing no code with
engine/ose/commands/logit.py, run to 1e-13. The layout and every printed digit are also checked on the
authors' real data: the 8 `logit` blocks of open-list package 5T2U2K (Replication.log), skipped when the
cache is absent.
"""
import io
import os
import re
import sys

import numpy as np
import pytest
from scipy import stats as SS

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "engine"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "harness"))

from ose import commands  # noqa: E402,F401
from ose.commands.logit import newton  # noqa: E402
from ose.dataset import Dataset, Variable  # noqa: E402
from ose.dta import write_dta  # noqa: E402
from ose.errors import Unsupported  # noqa: E402
from ose.interp import Interp  # noqa: E402
from ose.missing import SYSMISS  # noqa: E402

CACHE = os.environ.get("OSE_CACHE", os.path.expanduser("~/.cache/open-stats-engine"))


def data(n=900, seed=11, effect=1.2, share=0.17):
    rng = np.random.default_rng(seed)
    t = (rng.random(n) < share).astype(float)
    x = rng.normal(size=n)
    g = rng.integers(1, 4, size=n).astype(float)
    c = rng.integers(1, 41, size=n).astype(float)
    eta = 1.9 + effect * t + 0.3 * x - 0.4 * (g == 3)
    y = (rng.random(n) < 1 / (1 + np.exp(-eta))).astype(float)
    return dict(y=y, t=t, x=x, g=g, c=c)


def write(tmp_path, d):
    write_dta(Dataset([Variable(k, "double", v) for k, v in d.items()]), str(tmp_path / "d.dta"))


def run(src, tmp_path, linesize=None):
    p = tmp_path / "t.do"
    p.write_text(src)
    out = io.StringIO()
    it = Interp(cwd=str(tmp_path), out=out)
    if linesize:
        it.set_width(linesize - 1)
    it.run_file(str(p))
    return it, out.getvalue()


def irls(y, X, iters=200):
    """Weighted least squares on the working response, to machine precision. Returns b, V, ll."""
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        eta = X @ b
        p = 1 / (1 + np.exp(-eta))
        w = p * (1 - p)
        z = eta + (y - p) / w
        sw = np.sqrt(w)
        b = np.linalg.lstsq(X * sw[:, None], z * sw, rcond=None)[0]
    eta = X @ b
    p = 1 / (1 + np.exp(-eta))
    w = p * (1 - p)
    V = np.linalg.inv((X * w[:, None]).T @ X)
    ll = float(np.sum(np.where(y == 1, np.log(p), np.log(1 - p))))
    return b, V, ll


def test_numbers_match_independent_irls_and_stored_results(tmp_path):
    d = data()
    write(tmp_path, d)
    it, out = run("use d, clear\nlogit y t x i.g\n", tmp_path)
    X = np.column_stack([d["t"], d["x"], d["g"] == 2, d["g"] == 3, np.ones(len(d["y"]))]).astype(float)
    b, V, ll = irls(d["y"], X)
    assert np.allclose(it.e["_b"], b, atol=1e-8, rtol=0) and np.allclose(it.e["V"], V, atol=1e-9, rtol=1e-7)
    ybar = d["y"].mean()
    N = len(d["y"])
    ll0 = N * (ybar * np.log(ybar) + (1 - ybar) * np.log(1 - ybar))        # closed form, no iteration
    assert abs(it.e["ll"] - ll) < 1e-9 and abs(it.e["ll_0"] - ll0) < 1e-9
    assert abs(it.e["chi2"] - 2 * (ll - ll0)) < 1e-8 and it.e["df_m"] == 4 and it.e["N"] == N
    assert abs(it.e["r2_p"] - (1 - ll / ll0)) < 1e-12 and it.e["converged"] == 1
    se = np.sqrt(np.diag(V))
    zc = SS.norm.ppf(0.975)
    assert abs(it.e["V"][0, 0] ** 0.5 - se[0]) < 1e-8
    # a z row is printed from b/se and the normal tail
    row = next(ln for ln in out.splitlines() if ln.lstrip().startswith("t |"))
    assert f"{b[0] / se[0]:.2f}" in row and f"{2 * SS.norm.sf(abs(b[0] / se[0])):.3f}" in row
    assert abs(b[0] - zc * se[0]) < 10


def test_layout_iteration_log_header_and_z_table(tmp_path):
    d = data()
    write(tmp_path, d)
    it, out = run("use d, clear\nlogit y t\n", tmp_path)
    lines = out.splitlines()
    k = next(i for i, ln in enumerate(lines) if ln.startswith("Iteration 0:"))
    assert re.fullmatch(r"Iteration \d+:   log likelihood = +-?[\d.]+  ", lines[k])
    assert lines[k - 1] == ""
    n_it = len([ln for ln in lines if ln.startswith("Iteration ")])
    h = k + n_it + 1
    assert lines[h].startswith("Logistic regression" + " " * 37 + "Number of obs = ")
    assert lines[h + 1].startswith(" " * 56 + "LR chi2(1)    = ")
    assert lines[h + 2].startswith(" " * 56 + "Prob > chi2   = ")
    assert lines[h + 3].startswith("Log likelihood = ") and lines[h + 3][56:].startswith("Pseudo R2     = ")
    assert len(lines[h]) == 56 + 13 + 3 + 6
    assert lines[h + 5] == "-" * 78
    assert lines[h + 6] == "           y | Coefficient  Std. err.      z    P>|z|     [95% conf. interval]"
    # convergence rule (ose/ml.py): the last move is below 1e-7 relative and the one before it is not (the printed
    # values may or may not repeat: that depends on the size of the last move against the printed digits)
    X = np.column_stack([d["t"], np.ones(len(d["y"]))])
    _, _, lls, conv = newton(X, d["y"])
    assert conv and len(lls) == n_it
    assert abs(lls[-1] - lls[-2]) < 1e-7 * abs(lls[-1]) <= abs(lls[-2] - lls[-3])


def test_step_rule_expands_beyond_the_full_step_while_the_log_likelihood_rises():
    d = data(n=1600, effect=1.3, share=0.15)
    X = np.column_stack([d["t"], np.ones(len(d["y"]))])
    b2, _, l2, c2 = newton(X, d["y"])                       # rule 2 (default)
    b1, _, l1, c1 = newton(X, d["y"], expand=False)         # rule 1: plain full step
    assert c1 and c2 and l1[0] == l2[0]
    assert l2[1] > l1[1] + 1e-3                              # the expansion pays at iteration 1
    assert np.allclose(b1, b2, atol=1e-5) and len(l2) <= len(l1)
    # the step length is a multiple of 1/8 along the Newton direction (here the best one; ose/ml.py tests the rest)
    p0 = np.full(len(d["y"]), d["y"].mean())
    step = np.linalg.solve((X * (p0 * (1 - p0))[:, None]).T @ X, X.T @ (d["y"] - p0))
    b0 = np.array([0.0, np.log(d["y"].mean() / (1 - d["y"].mean()))])

    def ll(b):
        return float(np.sum(d["y"] * (X @ b) - np.logaddexp(0, X @ b)))
    best = max(range(8, 25), key=lambda m: ll(b0 + m / 8 * step))
    assert abs(ll(b0 + best / 8 * step) - l2[1]) < 1e-9


@pytest.mark.parametrize("cmd", [
    "logit y t x, vce(bootstrap)", "logit y t x, robust level(90)", "logit y t x [pweight=g], robust",
    "logit y t x, vce(jackknife)", "logit y t x, vce(cluster g) cl(t)",
    "logit y t x [fweight=g], robust", "logit y t x, or", "logit y t x, offset(x)", "logit y t x, noconstant", "logit y t x [fweight=g]",
    "logit y t x, level(90)",
])
def test_unpinned_logit_shapes_fail_loudly(tmp_path, cmd):
    write(tmp_path, data())
    with pytest.raises(Unsupported):
        run(f"use d, clear\n{cmd}\n", tmp_path)


def test_refusals_for_outcomes_collinearity_and_continuous_perfect_prediction(tmp_path):
    d = data()
    d["z"] = d["x"] * 2.0
    d["perfect"] = np.where(d["y"] == 0, 2.0 + np.abs(d["x"]), 0.0)
    d["y3"] = d["g"]
    write(tmp_path, d)
    for cmd in ("logit y3 t", "logit y x z", "logit y t perfect"):
        with pytest.raises(Unsupported):
            run(f"use d, clear\n{cmd}\n", tmp_path)


@pytest.mark.parametrize("options", ["", ", robust", ", cluster(c) nolog"])
def test_perfect_predictors_restrict_the_sample_in_order(tmp_path, options):
    d = data()
    d["y"][:7] = [0, 0, 0, 1, 1, 1, 1]
    d["first"] = np.zeros(len(d["y"]))
    d["first"][:3] = 1
    d["second"] = np.zeros(len(d["y"]))
    d["second"][2:5] = 1
    d["third"] = np.zeros(len(d["y"]))
    d["third"][3:7] = 1
    d["scale"] = np.arange(len(d["y"]), dtype=float) + 1
    d["t"][7] = SYSMISS
    d["keep"] = np.ones(len(d["y"]))
    d["keep"][8] = 0
    write(tmp_path, d)
    it, out = run("use d, clear\n"
                  f"logit y first c.first#c.scale c.second#c.scale third t x if keep {options}\n"
                  "generate kept = e(sample)\n", tmp_path, linesize=100)
    control, _ = run(f"use d, clear\nlogit y t x if _n > 9 {options}\n", tmp_path)
    assert [line.strip() for line in out.splitlines() if line.startswith("note:") or line.strip().endswith("obs not used")] == [
        "note: first != 0 predicts failure perfectly",
        "first dropped and 3 obs not used",
        "note: c.second#c.scale != 0 predicts success perfectly",
        "c.second#c.scale dropped and 2 obs not used",
        "note: third != 0 predicts success perfectly",
        "third dropped and 2 obs not used",
        "note: c.first#c.scale omitted because of collinearity",
    ]
    assert len([line for line in out.splitlines() if "(omitted)" in line]) == 4
    assert "Number of obs =    891" in out
    assert it.e["N"] == control.e["N"] == 891
    if "cluster" in options:
        assert it.e["N_clust"] == control.e["N_clust"] == 40
    np.testing.assert_array_equal(it.ds.var("kept").data, control.e["_sample"])
    np.testing.assert_allclose(it.e["_b"][4:], control.e["_b"], atol=1e-12)
    np.testing.assert_allclose(it.e["V"][4:, 4:], control.e["V"], atol=1e-12)
    assert not np.any(it.e["_b"][:4]) and not np.any(it.e["V"][:4, :])
    if not options:
        design = np.column_stack([d["t"][9:], d["x"][9:], np.ones(len(d["y"]) - 9)])
        b, V, ll = irls(d["y"][9:], design)
        np.testing.assert_allclose(it.e["_b"][4:], b, atol=1e-7)
        np.testing.assert_allclose(it.e["V"][4:, 4:], V, atol=1e-8)
        assert it.e["ll"] == pytest.approx(ll, abs=1e-9)


def test_perfect_prediction_counts_clusters_on_the_retained_rows(tmp_path):
    d = data()
    d["y"][:3] = 0
    d["perfect"] = np.zeros(len(d["y"]))
    d["perfect"][:3] = 1
    d["c"][:3] = 41
    write(tmp_path, d)
    it, out = run("use d, clear\nlogit y perfect x, cluster(c) nolog\n", tmp_path)
    control, _ = run("use d, clear\nlogit y x if _n > 3, cluster(c) nolog\n", tmp_path)
    lines = out.splitlines()
    first = next(i for i, x in enumerate(lines) if x.startswith("note:"))
    assert lines[first:first + 4] == ["note: perfect != 0 predicts failure perfectly",
                                      "      perfect dropped and 3 obs not used", "", ""]
    assert lines[first + 4].startswith("Logistic regression")
    assert f"adjusted for {len(set(d['c'][3:]))} clusters in" in out   # built, not a literal: the exporter's author-text check
    assert it.e["N_clust"] == control.e["N_clust"] == 40
    np.testing.assert_allclose(it.e["V"][1:, 1:], control.e["V"], atol=1e-12)


def test_sample_follows_if_and_missing(tmp_path):
    d = data()
    d["x"] = d["x"].copy()
    d["x"][:10] = 8.98846567431158e307            # .
    write(tmp_path, d)
    it, out = run("use d, clear\nlogit y t x if g != 2\n", tmp_path)
    n = int(((d["g"] != 2) & (d["x"] < 1e300)).sum())
    assert it.e["N"] == n and f"Number of obs = {n:>6,}" in out


@pytest.mark.parametrize("terms, control, names, options", [
    ("c.x#c.z", "xz", ["c.x#c.z"], "nolog"),
    ("z c.z#c.x x", "z xz x", ["z", "c.z#c.x", "x"], "nolog cluster(c)"),
])
def test_continuous_product_matches_generated_column(tmp_path, terms, control, names, options):
    d = data()
    d["z"] = np.random.default_rng(42).normal(size=len(d["y"]))
    d["xz"] = d["x"] * d["z"]
    d["x"][0] = d["z"][1] = SYSMISS
    d["xz"][:2] = SYSMISS
    write(tmp_path, d)
    model = "use d, clear\nlogit y {} if g != 2, " + options + "\n"
    expected, _ = run(model.format(control), tmp_path)
    fitted, output = run(model.format(terms), tmp_path)
    assert fitted.e["_colnames"] == names + ["_cons"]
    product = next(name for name in names if "#" in name)
    assert len([line for line in output.splitlines() if line.lstrip().startswith(product + " |")]) == 1
    sample = d["g"] != 2
    sample[:2] = False
    np.testing.assert_array_equal(fitted.e["_sample"], sample)
    np.testing.assert_array_equal(fitted.e["_sample"], expected.e["_sample"])
    for key in ("_b", "V"):
        np.testing.assert_allclose(fitted.e[key], expected.e[key], rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("command, reason", [
    ("logit y c.x#c.t c.x##c.t", "interaction of two continuous variables"),
    ("logit y c.x##c.t c.x#c.t", "interaction of two continuous variables"),
    ("logit y c.x#i.g", "without ##"),
    ("logit y i.g#i.c", "without ##"),
    ("logit y c.x#c.t#c.g", "without ##"),
    ("regress y c.x#c.t", "without ##"),
])
def test_continuous_product_scope(tmp_path, command, reason):
    write(tmp_path, data())
    with pytest.raises(Unsupported, match=reason):
        run(f"use d, clear\n{command}\n", tmp_path)


def test_continuous_product_checks_numeric_range_and_uses_logit_rank_guard(tmp_path):
    d = data()
    d["z"] = np.zeros_like(d["x"])
    write(tmp_path, d)
    with pytest.raises(Unsupported, match="collinear regressors"):
        run("use d, clear\nlogit y c.x#c.z\n", tmp_path)

    d["x"][0] = d["z"][0] = 1e200
    write(tmp_path, d)
    with pytest.raises(Unsupported, match="outside the numeric range"):
        run("use d, clear\nlogit y c.x#c.z\n", tmp_path)


def test_name_column_widens_for_a_13_character_dependent_variable(tmp_path):
    d = data()
    d["outcome_final"] = d.pop("y")
    write(tmp_path, d)
    it, out = run("use d, clear\nlogit outcome_final t\n", tmp_path, linesize=99)
    lines = out.splitlines()
    k = next(i for i, ln in enumerate(lines) if ln.startswith("outcome_final |"))
    assert lines[k - 1] == "-" * 79 and lines[k + 1] == "-" * 14 + "+" + "-" * 64


def hand_sandwich(d, cols, cluster):
    """Clustered covariance written out for the test, sharing no code with the engine: converged b from IRLS, then
    V = G/(G-1) A^-1 B A^-1 with A = sum_i p_i(1-p_i) x_i x_i' and B = sum over clusters of s_g s_g', where
    s_g = sum over the rows of the cluster of x_i (y_i - p_i). Groups are built with a dict of row lists."""
    X = np.column_stack(cols + [np.ones(len(d["y"]))]).astype(float)
    b, _, _ = irls(d["y"], X)
    p = 1 / (1 + np.exp(-(X @ b)))
    A = np.zeros((X.shape[1],) * 2)
    for i in range(len(p)):
        A += p[i] * (1 - p[i]) * np.outer(X[i], X[i])
    groups = {}
    for i in range(len(p)):
        groups.setdefault(cluster[i], []).append(i)
    B = np.zeros_like(A)
    for rows in groups.values():
        s = sum(X[i] * (d["y"][i] - p[i]) for i in rows)
        B += np.outer(s, s)
    G = len(groups)
    Ai = np.linalg.inv(A)
    return b, Ai @ B @ Ai * (G / (G - 1.0)), G


def body(out):
    """Everything the logit command printed, without the echo line."""
    lines = out.splitlines()
    k = next(i for i, ln in enumerate(lines) if ln.startswith(". logit"))
    return "\n".join(lines[k + 1:])


def test_clustered_covariance_matches_a_hand_written_sandwich(tmp_path):
    d = data()
    write(tmp_path, d)
    cols = [d["t"], d["x"], d["g"] == 2, d["g"] == 3]
    b, V, G = hand_sandwich(d, cols, d["c"])
    for cmd in ("logit y t x i.g, cl(c)", "logit y t x i.g, cluster(c)", "logit y t x i.g, vce(cluster c)",
                "logit y t x i.g, vce(cl c)", "logit y t x i.g, robust cl(c)"):
        it, out = run(f"use d, clear\n{cmd}\n", tmp_path)
        assert np.allclose(it.e["_b"], b, atol=1e-6, rtol=0), cmd
        assert np.allclose(it.e["V"], V, atol=1e-6, rtol=1e-5), cmd
        bs, Vs = b[:-1], V[:-1, :-1]
        assert abs(it.e["chi2"] - float(bs @ np.linalg.solve(Vs, bs))) < 1e-4 * it.e["chi2"], cmd
        assert it.e["vcetype"] == "Robust" and it.e["chi2type"] == "Wald" and it.e["vce"] == "cluster"
        assert it.e["N_clust"] == G == 40 and it.e["clustvar"] == "c"
        assert abs(it.e["p"] - float(SS.chi2.sf(it.e["chi2"], 4))) < 1e-12


def test_robust_without_cluster_is_the_sandwich_with_one_row_per_cluster(tmp_path):
    d = data()
    write(tmp_path, d)
    n = len(d["y"])
    cols = [d["t"], d["x"], d["g"] == 2, d["g"] == 3]
    b, V, G = hand_sandwich(d, cols, np.arange(n))
    assert G == n
    for cmd in ("logit y t x i.g, robust", "logit y t x i.g, vce(robust)", "logit y t x i.g, vce(r) nolog",
                "logit y t x i.g, robust nolog"):
        it, out = run(f"use d, clear\n{cmd}\n", tmp_path)
        assert np.allclose(it.e["_b"], b, atol=1e-6, rtol=0), cmd
        assert np.allclose(it.e["V"], V, atol=1e-6, rtol=1e-5), cmd
        bs, Vs = b[:-1], V[:-1, :-1]
        assert abs(it.e["chi2"] - float(bs @ np.linalg.solve(Vs, bs))) < 1e-4 * it.e["chi2"], cmd
        assert it.e["vcetype"] == "Robust" and it.e["chi2type"] == "Wald" and it.e["vce"] == "robust"
        assert "N_clust" not in it.e and "clustvar" not in it.e
        assert abs(it.e["p"] - float(SS.chi2.sf(it.e["chi2"], 4))) < 1e-12
    # same sample rule as the default covariance: a missing regressor drops the row
    d2 = dict(d)
    d2["x"] = d["x"].copy()
    d2["x"][:5] = np.nan
    write(tmp_path, d2)
    it, out = run("use d, clear\nlogit y t x, robust\n", tmp_path)
    assert it.e["N"] == n - 5


def test_factor_with_one_level_in_the_sample_is_omitted_with_a_note(tmp_path):
    d = data()
    write(tmp_path, d)
    # g is 1, 2 or 3 in the data: inside `if g > 1` the base is the lowest sampled level (2), as in regress
    it, _ = run("use d, clear\nlogit y t i.g if g > 1, robust\n", tmp_path)
    assert it.e["rank"] == 3
    # a factor with a single level in the sample (`if g == 3`) is omitted with a note (newer-release layout)
    it, out = run("use d, clear\nlogit y t i.g if g == 3\n", tmp_path)
    control, _ = run("use d, clear\nlogit y t if g == 3\n", tmp_path)
    assert "note: 3.g omitted because of collinearity" in out and "3.g |          0  (omitted)" in out
    np.testing.assert_allclose(it.e["_b"][[0, 2]], control.e["_b"], atol=1e-12)
    assert not it.e["_b"][1] and it.e["rank"] == control.e["rank"] == 2
    it, _ = run("use d, clear\nlogit y t i.g if x > -9, robust\n", tmp_path)       # all levels present: fits
    assert it.e["rank"] == 4


def factor_data():
    """Binary factors f and h whose 1 rows all fail, a constant z, and one with success only (s)."""
    d = data(n=600, seed=5)
    n = len(d["y"])
    d["f"] = np.zeros(n)
    d["f"][:4] = 1
    d["h"] = np.zeros(n)
    d["h"][10:13] = 1
    d["s"] = np.zeros(n)
    d["s"][20:23] = 1
    d["z"] = np.zeros(n)
    d["y"][:4] = 0
    d["y"][10:13] = 0
    d["y"][20:23] = 1
    return d


@pytest.mark.parametrize("options", ["", ", robust"])
def test_factor_level_perfect_prediction_prints_the_newer_layout(tmp_path, options):
    d = factor_data()
    write(tmp_path, d)
    it, out = run(f"use d, clear\nlogit y i.f i.h t x i.z{options}\n", tmp_path)
    control, _ = run(f"use d, clear\nlogit y t x if _n > 13 | _n < 11 & _n > 4{options}\n", tmp_path)
    lines = out.splitlines()
    first = next(i for i, x in enumerate(lines) if x.startswith("note:"))
    assert lines[first - 1:first + 9] == [
        "",
        "note: 0.f != 1 predicts failure perfectly;",
        "      0.f omitted and 4 obs not used.",
        "",
        "note: 0.h != 1 predicts failure perfectly;",
        "      0.h omitted and 3 obs not used.",
        "",
        "note: 1.f omitted because of collinearity",
        "note: 1.h omitted because of collinearity",
        "note: 0.z omitted because of collinearity"]
    assert lines[first + 9].startswith("Iteration 0:")
    shown = {x.split("|")[0].strip(): x.split("|")[1].strip() for x in lines
             if x.count("|") == 1 and x.split("|")[0].strip() in ("1.f", "1.h", "0.z")}
    assert shown == {"1.f": "0  (empty)", "1.h": "0  (empty)", "0.z": "0  (omitted)"}
    assert it.e["N"] == control.e["N"] == len(d["y"]) - 7 and "Number of obs =    593" in out
    assert it.e["k"] == control.e["k"] == 3
    keep = np.ones(len(d["y"]), dtype=bool)
    keep[:4] = keep[10:13] = False
    np.testing.assert_array_equal(it.e["_sample"], keep)
    np.testing.assert_allclose(it.e["_b"][[2, 3, 5]], control.e["_b"], atol=1e-12)
    assert not np.any(it.e["_b"][[0, 1, 4]])
    if not options:
        design = np.column_stack([d["t"][keep], d["x"][keep], np.ones(keep.sum())])
        b, V, ll = irls(d["y"][keep], design)
        # The shared ml stop rule (ose/ml.py) ends on the iterate Stata ends on, not the exact optimum, so b is
        # compared in standard errors; the log likelihood is flat there and must agree closely.
        se = np.sqrt(np.diag(V))
        assert np.max(np.abs(it.e["_b"][[2, 3, 5]] - b) / se) < 1e-4
        assert it.e["ll"] == pytest.approx(ll, abs=1e-9)


def test_factor_level_note_names_success_when_the_level_rows_all_succeed(tmp_path):
    write(tmp_path, factor_data())
    _, out = run("use d, clear\nlogit y i.s t x\n", tmp_path)
    assert "note: 0.s != 1 predicts success perfectly;" in out and "      0.s omitted and 3 obs not used." in out


def test_sole_level_without_a_perfect_predictor_prints_only_the_collinearity_note(tmp_path):
    write(tmp_path, factor_data())
    _, out = run("use d, clear\nlogit y t x i.z\n", tmp_path)
    lines = out.splitlines()
    k = next(i for i, x in enumerate(lines) if x.startswith("note:"))
    assert lines[k - 1] == "" and lines[k] == "note: 0.z omitted because of collinearity"
    assert lines[k + 1].startswith("Iteration 0:")


@pytest.mark.parametrize("cmd, reason", [
    ("logit y i.f t x, nolog", "nolog"),
    ("logit y f i.h t x", "both"),                       # plain `dropped` wording with the factor-level layout
    ("logit y i.g1 t x", "perfect predictor"),          # three levels: not witnessed
    ("logit y ib0.f t x", "perfect predictor"),         # explicit base: not witnessed
    ("logit y i.z", "no estimable regressors"),
])
def test_factor_level_forms_outside_the_witnessed_shapes_are_refused(tmp_path, cmd, reason):
    d = factor_data()
    d["g1"] = np.where(d["f"] == 1, 2.0, np.where(d["h"] == 1, 1.0, 0.0))
    write(tmp_path, d)
    with pytest.raises(Unsupported, match=reason):
        run(f"use d, clear\n{cmd}\n", tmp_path)


def test_robust_layout_has_no_cluster_note_and_a_robust_title(tmp_path):
    write(tmp_path, data())
    _, out = run("use d, clear\nlogit y t x i.g, robust\n", tmp_path)
    lines = out.splitlines()
    k = next(i for i, ln in enumerate(lines) if ln.startswith("Iteration 0:"))
    assert all("log pseudolikelihood =" in ln for ln in lines[k:k + 2])
    h = next(i for i, ln in enumerate(lines) if ln.startswith("Logistic regression"))
    assert re.fullmatch(r" +Wald chi2\(4\) += +\d+\.\d\d", lines[h + 1])
    assert re.match(r"Log pseudolikelihood = +-?[\d.]+ +Pseudo R2 += +\d\.\d{4}$", lines[h + 3])
    assert lines[h + 4] == "" and "adjusted for" not in out
    assert set(lines[h + 5]) == {"-"}
    assert lines[h + 6] == " " * 13 + "|" + " " * 15 + "Robust"
    assert lines[h + 7].endswith("Coefficient  std. err.      z    P>|z|     [95% conf. interval]")


def test_cluster_layout_header_note_and_z_table(tmp_path):
    write(tmp_path, data())
    _, out = run("use d, clear\nlogit y t x i.g, cluster(c)\n", tmp_path)
    lines = out.splitlines()
    k = next(i for i, ln in enumerate(lines) if ln.startswith("Iteration 0:"))
    assert all("log pseudolikelihood =" in ln for ln in lines[k:k + 2])
    h = next(i for i, ln in enumerate(lines) if ln.startswith("Logistic regression"))
    assert lines[h].endswith("Number of obs =    900")
    assert re.fullmatch(r" +Wald chi2\(4\) += +\d+\.\d\d", lines[h + 1])
    assert re.fullmatch(r" +Prob > chi2 += +\d\.\d{4}", lines[h + 2])
    assert re.match(r"Log pseudolikelihood = +-?[\d.]+ +Pseudo R2 += +\d\.\d{4}$", lines[h + 3])
    assert lines[h + 5] == "(Std. err. adjusted for 40 clusters in c)".rjust(78)
    assert lines[h + 7] == " " * 13 + "|" + " " * 15 + "Robust"
    assert lines[h + 8].endswith("Coefficient  std. err.      z    P>|z|     [95% conf. interval]")


def test_nolog_drops_the_iteration_lines_and_the_blank_after_them(tmp_path):
    write(tmp_path, data())
    _, a = run("use d, clear\nlogit y t x, cl(c)\n", tmp_path)
    _, b = run("use d, clear\nlogit y t x, cl(c) nolog\n", tmp_path)
    assert "Iteration" in a and "Iteration" not in b
    assert body(b).startswith("\nLogistic regression")
    assert body(a).split("\n\nLogistic regression", 1)[1] == body(b).split("\nLogistic regression", 1)[1]


def test_iteration_label_pads_to_the_log_width_for_two_digit_iterations():
    from ose.commands.logit import iteration_line
    assert iteration_line(3, "pseudolikelihood", -151.62503) == "Iteration 3:   log pseudolikelihood = -151.62503  "
    assert iteration_line(10, "pseudolikelihood", -48.213756) == "Iteration 10:  log pseudolikelihood = -48.213756  "


def test_missing_cluster_value_drops_the_row(tmp_path):
    d = data()
    c = d["c"].copy()
    c[:7] = np.nan
    d["cl"] = c
    write(tmp_path, d)
    it, out = run("use d, clear\nlogit y t x, cl(cl)\n", tmp_path)
    assert it.e["N"] == 893 and "Number of obs =    893" in out


def test_fewer_clusters_than_parameters_is_refused(tmp_path):
    write(tmp_path, data())
    with pytest.raises(Unsupported, match="clusters"):
        run("use d, clear\nlogit y t x i.g, cl(g)\n", tmp_path)


def test_fitted_probability_within_1e5_of_zero_or_one_is_refused(tmp_path):
    """Every AIZHJO block that prints `Note: N failures and 0 successes completely determined.` has at least 33
    observations within 1e-5 of 0 or 1, and no block without the note has any; the note's count is not reproduced,
    so the command is refused rather than printed without it. Here 5 rows sit at x = -14 with y = 0 under a
    moderate slope (no separation, no extreme coefficient): their fitted probability is about 1e-6."""
    d = data()
    x = d["x"].copy()
    x[:5] = -14.0
    y = (np.random.default_rng(3).random(len(x)) < 1 / (1 + np.exp(-(0.3 + 1.0 * x)))).astype(float)
    y[:5] = 0.0
    d["x"], d["y"] = x, y
    write(tmp_path, d)
    with pytest.raises(Unsupported, match="within 1e-5"):
        run("use d, clear\nlogit y x t, cl(c)\n", tmp_path)
    d["x"][:5] = 0.0
    write(tmp_path, d)
    run("use d, clear\nlogit y x t, cl(c)\n", tmp_path)       # the same command prints when no row is that extreme


CASE = os.path.join(os.path.dirname(__file__), "..", "cases", "open", "dv-5T2U2K-Replication.json")


def _pins():
    """The data file and the expected log with the SHA-256 pins of the open case (case provenance contract)."""
    import json
    case = json.load(open(CASE))
    data = next(f for f in case["files"] if f["file_id"] == 7240173)
    return [(os.path.join(CACHE, "dataverse", "7240173.orig"), data["sha256"]),
            (os.path.join(CACHE, "dataverse", str(case["expected_log"]["file_id"])), case["expected_log"]["sha256"])]


def _verified(pins):
    """Fails if any present input does not match its pin; then None if any input is absent (offline skip).
    Every present file is checked first, so a missing partner cannot hide a corrupt cached file."""
    import hashlib
    for p, want in pins:
        if os.path.exists(p):
            got = hashlib.sha256(open(p, "rb").read()).hexdigest()
            assert got == want, f"{os.path.basename(p)}: sha256 {got} does not match the case pin {want}"
    if not all(os.path.exists(p) for p, _ in pins):
        return None
    return [p for p, _ in pins]


def _real_blocks():
    paths = _verified(_pins())
    if paths is None:
        return None, None
    dta, log = paths
    L = open(log, errors="replace").read().split("\n")
    out = []
    for i, ln in enumerate(L):
        if not re.match(r"^\. logit\b", ln):
            continue
        j = i + 1
        block = []
        while j < len(L) and not L[j].startswith(". "):
            block.append(L[j])
            j += 1
        while block and block[-1] == "":
            block.pop()
        out.append((ln[2:].rstrip().rstrip(","), block))
    return dta, out


def test_authors_eight_logit_blocks_are_identical(tmp_path):
    dta, blocks = _real_blocks()
    if dta is None:
        pytest.skip("authors' files not in OSE_CACHE")
    assert len(blocks) == 8
    import shutil
    shutil.copyfile(dta, tmp_path / "d.dta")
    for cmd, expected in blocks:
        it, out = run(f"use d, clear\n{cmd}\n", tmp_path, linesize=99)
        lines = out.splitlines()
        k = next(i for i, ln in enumerate(lines) if ln.startswith(". logit"))
        got = []
        for ln in lines[k + 1:]:
            if ln.startswith(". "):
                break
            got.append(ln)
        while got and got[-1] == "":
            got.pop()
        assert got == expected, cmd


def test_cached_inputs_are_checked_against_the_case_pins(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.write_bytes(b"one")
    import hashlib
    pin = hashlib.sha256(b"one").hexdigest()
    assert _verified([(str(a), pin), (str(b), pin)]) is None          # absent input: offline skip
    b.write_bytes(b"substituted")
    with pytest.raises(AssertionError, match="does not match the case pin"):
        _verified([(str(a), pin), (str(b), pin)])
    b.write_bytes(b"one")
    assert _verified([(str(a), pin), (str(b), pin)]) == [str(a), str(b)]
    # A corrupt file must fail even when its partner is absent: every present input is checked before the skip.
    c = tmp_path / "c"
    b.write_bytes(b"substituted")
    for pins in ([(str(c), pin), (str(b), pin)], [(str(b), pin), (str(c), pin)]):
        with pytest.raises(AssertionError, match="does not match the case pin"):
            _verified(pins)
    assert [p.split(os.sep)[-1] for p, _ in _pins()] == ["7240173.orig", "7240176"]


def test_margins_atmeans_after_a_perfect_prediction_cut_lists_the_empty_factor_bare(tmp_path):
    """Layout from the open EX9SDT log (10871675 l.1650-1689); data invented. After the cut, f holds level 0 only and
    1.f is (empty): the At: list shows `f = 0` without (mean), and the effect is the one of the same fit without f
    on the retained rows (b_f is 0 and f is 0 at the profile)."""
    d = factor_data()
    write(tmp_path, d)
    it, out = run("use d, clear\nlogit y i.f t x, robust\nmargins, dydx(x) atmeans post\n", tmp_path)
    control, ref = run("use d, clear\nlogit y t x if f == 0, robust\nmargins, dydx(x) atmeans post\n", tmp_path)
    at = out.splitlines()
    first = at.index("dy/dx wrt:  x") + 1
    assert at[first:first + 3] == ["At: f =        0", "    t = .1761745 (mean)", "    x = .0768667 (mean)"]
    assert f"Number of obs = {len(d['y']) - 4:,}" in out
    control_at = ref[ref.index("Conditional"):].splitlines()[5:7]
    assert [x[4:] for x in control_at] == [x[4:] for x in at[first + 1:first + 3]]   # same means, f aside
    np.testing.assert_allclose(it.e["_b"], control.e["_b"], rtol=1e-10)
    np.testing.assert_allclose(it.e["V"], control.e["V"], rtol=1e-8)


@pytest.mark.parametrize("level", [1, 3])
def test_margins_atmeans_lists_an_omitted_one_level_factor_bare(tmp_path, level):
    """Layout from the open EX9SDT log (10871675 l.4045, l.4222); data invented. Inside `if g == #` the factor holds
    one level and its column is (omitted): the At: list shows `g = #` without (mean), and the effect equals the one
    of the same fit without i.g. No perfect-prediction cut is involved, so the fit stores its own design rebuild."""
    d = data()
    write(tmp_path, d)
    it, out = run(f"use d, clear\nlogit y t x i.g if g == {level}, robust\nmargins, dydx(x) atmeans post\n",
                  tmp_path)
    control, ref = run(f"use d, clear\nlogit y t x if g == {level}, robust\nmargins, dydx(x) atmeans post\n",
                       tmp_path)
    at = out.splitlines()
    first = at.index("dy/dx wrt:  x") + 1
    above = at[first + 1].removesuffix(" (mean)")
    assert at[first + 2] == f"    g = {level:>{len(above) - 8}d}"      # right edge of the values above
    assert [x[4:] for x in at[first:first + 2]] == [x[4:] for x in ref.splitlines()[ref.splitlines().index("dy/dx wrt:  x") + 1:][:2]]
    np.testing.assert_allclose(it.e["_b"], control.e["_b"], rtol=1e-10)
    np.testing.assert_allclose(it.e["V"], control.e["V"], rtol=1e-8)


def test_margins_atmeans_with_empty_and_omitted_factors_together(tmp_path):
    """Both bare forms in one At: list, as in the EX9SDT log l.4045 block (data invented)."""
    d = factor_data()
    write(tmp_path, d)
    it, out = run("use d, clear\nlogit y i.f t x i.z\nmargins, dydx(x) atmeans post\n", tmp_path)
    at = out.splitlines()
    first = at.index("dy/dx wrt:  x") + 1
    assert at[first] == "At: f =        0" and at[first + 3] == "    z =        0"


def test_margins_atmeans_refuses_other_one_level_factors(tmp_path):
    d = factor_data()
    write(tmp_path, d)
    # the average-effects form after a cut is in no log
    with pytest.raises(Unsupported):
        run("use d, clear\nlogit y i.f t x, robust\nmargins, post dydx(x)\n", tmp_path)
