"""xtreg (random effects): numbers against independent references, layout, stored results and refusals.

Independent references used here, none sharing code with engine/ose/commands/xtreg.py:
  * `reference()` below: plain Python loops over groups for the within and between regressions, then a dense
    block-diagonal GLS with Omega_i = s2_e I + s2_u 11' for every group (an explicit matrix inverse per group);
  * the matrix-weighted combination of the within and between estimators (Baltagi), exact for a balanced panel;
  * constants from the `linearmodels` 7.1 RandomEffects estimator (a different implementation), run on the
    same invented unbalanced panel in a container; the pin is recorded in docs/estimators/xtreg.md.
"""
import io
from pathlib import Path
import re
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine"))

from ose import commands  # noqa: E402,F401
from ose.dataset import Dataset, Variable  # noqa: E402
from ose.errors import StataError, Unsupported  # noqa: E402
from ose.interp import Interp  # noqa: E402
from ose.missing import SYSMISS  # noqa: E402


def small_panel(seed=21, n=40):
    """Unbalanced: 1 to 5 rows per group, two varying regressors and one that is constant within a group."""
    rng = np.random.default_rng(seed)
    sizes = rng.integers(1, 6, size=n)
    g = np.repeat(np.arange(1, n + 1), sizes)
    size = len(g)
    u = rng.normal(scale=0.7, size=n)[g - 1]
    x1 = rng.normal(size=size)
    x2 = (rng.random(size) < 0.4).astype(float)
    inv = rng.normal(size=n)[g - 1]
    y = 1.0 + 0.5 * x1 - 0.8 * x2 + 0.3 * inv + u + rng.normal(scale=0.9, size=size)
    t = np.concatenate([np.arange(1, s + 1) for s in sizes]).astype(float)
    return dict(g=g.astype(float), t=t, y=y, x1=x1, x2=x2, inv=inv)


def balanced_panel(n=30, periods=4, seed=5):
    rng = np.random.default_rng(seed)
    g = np.repeat(np.arange(1, n + 1), periods).astype(float)
    t = np.tile(np.arange(1, periods + 1), n).astype(float)
    x = rng.normal(size=n * periods) + 0.5 * np.repeat(rng.normal(size=n), periods)
    z = rng.normal(size=n * periods)
    y = 2.0 + 1.5 * x - z + np.repeat(rng.normal(scale=1.0, size=n), periods) + rng.normal(size=n * periods)
    return dict(g=g, t=t, y=y, x=x, z=z)


def interpreter(data, xtset="xtset g t"):
    out = io.StringIO()
    it = Interp(out=out)
    it.ds = Dataset([Variable(name, "double", np.asarray(val, dtype=float)) for name, val in data.items()])
    if xtset:
        it.exec_line(xtset)
    return it, out


def reference(data, regressors, *, clustered=False):
    """Swamy-Arora random effects with explicit loops and dense matrices. Returns b (constant last), V, s2_u, s2_e."""
    g, y = data["g"], data["y"]
    X = np.column_stack([data[r] for r in regressors])
    ids = sorted(set(g))
    N, K = X.shape
    n = len(ids)
    members = [np.flatnonzero(g == i) for i in ids]
    # within
    rows_w, y_w = [], []
    for m in members:
        rows_w.append(X[m] - X[m].mean(axis=0))
        y_w.append(y[m] - y[m].mean())
    Xw, yw = np.vstack(rows_w), np.concatenate(y_w)
    keep = [j for j in range(K) if np.abs(Xw[:, j]).max() > 1e-9]
    bw, *_ = np.linalg.lstsq(Xw[:, keep], yw, rcond=None)
    rss_w = float(np.sum((yw - Xw[:, keep] @ bw) ** 2))
    s2_e = rss_w / (N - n - len(keep))
    # between, with the constant
    Xb = np.array([np.r_[X[m].mean(axis=0), 1.0] for m in members])
    yb = np.array([y[m].mean() for m in members])
    bb, *_ = np.linalg.lstsq(Xb, yb, rcond=None)
    rank_b = np.linalg.matrix_rank(Xb)
    s2_b = float(np.sum((yb - Xb @ bb) ** 2)) / (n - rank_b)
    t_h = n / sum(1.0 / len(m) for m in members)
    s2_u = s2_b - s2_e / t_h
    # dense GLS
    Z = np.column_stack([X, np.ones(N)])
    A = np.zeros((K + 1, K + 1))
    c = np.zeros(K + 1)
    omegas = []
    for m in members:
        om = s2_e * np.eye(len(m)) + s2_u * np.ones((len(m), len(m)))
        oi = np.linalg.inv(om)
        omegas.append(oi)
        A += Z[m].T @ oi @ Z[m]
        c += Z[m].T @ oi @ y[m]
    b = np.linalg.solve(A, c)
    if clustered:
        inverse = np.linalg.inv(A)
        scores = [Z[m].T @ oi @ (y[m] - Z[m] @ b) for m, oi in zip(members, omegas)]
        meat = sum(np.outer(score, score) for score in scores)
        V = (n / (n - 1)) * ((N - 1) / (N - K - 1)) * inverse @ meat @ inverse
    else:
        q = sum(float((y[m] - Z[m] @ b) @ oi @ (y[m] - Z[m] @ b)) for m, oi in zip(members, omegas))
        V = q / (N - K - 1) * np.linalg.inv(A)
    return b, V, s2_u, s2_e


def fitted(it, regressors, depvar="y"):
    return it.e["_b"], it.e["V"]


def run(it, line):
    it.exec_line(line)


@pytest.mark.parametrize("make,regs", [
    (small_panel, ["x1", "x2", "inv"]),
    (balanced_panel, ["x", "z"]),
])
def test_matches_the_loop_and_dense_gls_reference(make, regs):
    data = make()
    it, _ = interpreter(data)
    run(it, "xtreg y " + " ".join(regs))
    b, V, s2_u, s2_e = reference(data, regs)
    np.testing.assert_allclose(it.e["_b"], b, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(it.e["V"], V, rtol=1e-9, atol=1e-14)
    assert it.e["sigma_u"] == pytest.approx(np.sqrt(s2_u), rel=1e-12)
    assert it.e["sigma_e"] == pytest.approx(np.sqrt(s2_e), rel=1e-12)
    assert it.e["rho"] == pytest.approx(s2_u / (s2_u + s2_e), rel=1e-12)
    assert it.e["_colnames"] == regs + ["_cons"]


# linearmodels 7.1 RandomEffects(y, [const, x1, x2, inv]) on small_panel(), printed to 12 digits: parameters, standard
# errors, variance of the effects and of the residual
LM_PARAMS = [1.008747153151, 0.52526630395, -0.867264617922, 0.500907527717]
LM_SE = [0.166746743845, 0.09890402143, 0.172519245119, 0.165055317363]
LM_VARIANCES = (0.437178, 0.798158)       # printed to 6 digits


def test_matches_the_pinned_linearmodels_result():
    it, _ = interpreter(small_panel())
    run(it, "xtreg y x1 x2 inv")
    b = np.r_[it.e["_b"][-1], it.e["_b"][:-1]]
    se = np.sqrt(np.diag(it.e["V"]))
    se = np.r_[se[-1], se[:-1]]
    np.testing.assert_allclose(b, LM_PARAMS, rtol=1e-9)
    np.testing.assert_allclose(se, LM_SE, rtol=1e-9)
    assert it.e["sigma_u"] ** 2 == pytest.approx(LM_VARIANCES[0], abs=6e-7)
    assert it.e["sigma_e"] ** 2 == pytest.approx(LM_VARIANCES[1], abs=6e-7)


def test_balanced_panel_is_the_weighted_combination_of_within_and_between():
    data = balanced_panel()
    it, _ = interpreter(data)
    run(it, "xtreg y x z")
    g, y = data["g"], data["y"]
    X = np.column_stack([data["x"], data["z"]])
    n, periods = 30, 4
    Xg = X.reshape(n, periods, 2)
    yg = y.reshape(n, periods)
    Xm, ym = Xg.mean(axis=1), yg.mean(axis=1)
    Xw = (Xg - Xm[:, None, :]).reshape(-1, 2)
    yw = (yg - ym[:, None]).reshape(-1)
    Sxx_w = Xw.T @ Xw
    Sxy_w = Xw.T @ yw
    Xc = Xm - Xm.mean(axis=0)
    Sxx_b = periods * Xc.T @ Xc
    Sxy_b = periods * Xc.T @ (ym - ym.mean())
    s2_e, s2_u = it.e["sigma_e"] ** 2, it.e["sigma_u"] ** 2
    lam = s2_e / (s2_e + periods * s2_u)          # weight of the between variation, balanced panel
    slopes = np.linalg.solve(Sxx_w + lam * Sxx_b, Sxy_w + lam * Sxy_b)
    np.testing.assert_allclose(it.e["_b"][:2], slopes, rtol=1e-10)


def test_header_and_table_layout():
    data = small_panel()
    it, out = interpreter(data)
    run(it, "xtreg y x1 x2 inv")
    text = out.getvalue().split("\n")
    first = next(i for i, ln in enumerate(text) if ln.startswith("Random-effects GLS regression"))
    block = text[first - 1:first + 12]
    assert block[0] == ""
    assert block[1].index("Number of obs") == 48 and block[1].rindex("=") == 66 and block[1].endswith("132")
    assert block[2].startswith("Group variable: g ") and block[2].index("Number of groups") == 48
    assert block[2].rindex("=") == 66 and block[2].endswith("40")
    assert block[4].startswith("R-squared:") and block[4].index("Obs per group:") == 48
    assert re.match(r"     Within  = 0\.\d{4} ", block[5]) and block[5].endswith("min =          1")
    assert re.match(r"     Between = 0\.\d{4} ", block[6]) and re.search(r"avg = +\d\.\d$", block[6])
    assert re.match(r"     Overall = 0\.\d{4} ", block[7]) and block[7].endswith("max =          5")
    assert block[5].index("min") == block[6].index("avg") == block[7].index("max") == 62
    assert block[9].startswith(" " * 48 + "Wald chi2(3)") and block[9].rindex("=") == 66
    assert block[10].startswith("corr(u_i, X) = 0 (assumed)") and block[10].index("Prob > chi2") == 48
    table = text[first + 11:]
    assert table[0] == "-" * 78
    assert "Coefficient  Std. err.      z    P>|z|     [95% conf. interval]" in table[1]
    labels = [ln.split("|")[0].strip() for ln in table[3:]]
    assert labels[:5] == ["x1", "x2", "inv", "_cons", ""] or labels[:4] == ["x1", "x2", "inv", "_cons"]
    sig = [ln for ln in table if "sigma_u" in ln or "sigma_e" in ln or "rho |" in ln]
    assert len(sig) == 3 and sig[2].endswith("(fraction of variance due to u_i)")
    assert table[table.index(sig[0]) - 1].replace("+", "-") == "-" * 78
    assert "P>|t|" not in "\n".join(table)


def test_re_option_is_the_default():
    data = small_panel()
    a, out_a = interpreter(data)
    b, out_b = interpreter(data)
    run(a, "xtreg y x1 x2")
    run(b, "xtreg y x1 x2, re")
    assert out_a.getvalue().replace("xtreg y x1 x2\n", "") == out_b.getvalue().replace("xtreg y x1 x2, re\n", "")
    np.testing.assert_array_equal(a.e["_b"], b.e["_b"])


def test_stored_results_and_sample():
    data = small_panel()
    data["x1"] = data["x1"].copy()
    data["x1"][[3, 50]] = SYSMISS
    it, _ = interpreter(data)
    run(it, "xtreg y x1 x2 if t < 5")
    expected = (data["t"] < 5) & (data["x1"] < SYSMISS)
    run(it, "generate byte used = e(sample)")
    np.testing.assert_array_equal(it.ds.var("used").data, expected)
    n_groups = len(set(data["g"][expected]))
    assert it.eval_scalar_expr("e(N)") == expected.sum()
    assert it.eval_scalar_expr("e(N_g)") == n_groups
    assert it.eval_scalar_expr("e(df_m)") == 2
    for name in ("sigma_u", "sigma_e", "rho", "chi2"):
        assert it.eval_scalar_expr(f"e({name})") > 0
    assert it.eval_scalar_expr("e(rho)") == pytest.approx(
        it.e["sigma_u"] ** 2 / (it.e["sigma_u"] ** 2 + it.e["sigma_e"] ** 2))
    assert "df_r" not in it.e
    assert it.eval_scalar_expr("_b[x2]") == it.e["_b"][1]
    assert np.all(np.linalg.eigvalsh(it.e["V"]) > 0)


def test_factor_terms_and_time_invariant_regressors():
    data = small_panel()
    data["wave"] = (data["t"] % 3) + 1
    it, out = interpreter(data)
    run(it, "xtreg y x1 i.wave inv")
    assert it.e["_colnames"] == ["x1", "2.wave", "3.wave", "inv", "_cons"]
    assert "wave |" in out.getvalue() and "(base)" not in out.getvalue().split("Random-effects")[1].split("wave |")[0]
    regs = ["x1", "w2", "w3", "inv"]
    data["w2"] = (data["wave"] == 2).astype(float)
    data["w3"] = (data["wave"] == 3).astype(float)
    b, V, _, _ = reference(data, regs)
    np.testing.assert_allclose(it.e["_b"], b, rtol=1e-9)
    np.testing.assert_allclose(it.e["V"], V, rtol=1e-8, atol=1e-14)


@pytest.mark.parametrize("make, regs", [(small_panel, ["x1", "x2", "inv"]), (balanced_panel, ["x", "z"])])
def test_panel_clustered_re_matches_dense_gls(make, regs):
    data = make()
    cmd = "xtreg y " + " ".join(regs)
    unclustered, _ = interpreter(data)
    run(unclustered, cmd)
    expected_b, expected_v, _, _ = reference(data, regs, clustered=True)
    assert not np.allclose(unclustered.e["V"], expected_v)
    for options in ("robust", "re robust", "vce(cluster g)", "re vce(cluster g)",
                    "i(g) re vce(cluster g)", "i(g) robust"):
        it, out = interpreter(data)
        run(it, f"{cmd}, {options}")
        np.testing.assert_array_equal(it.e["_b"], unclustered.e["_b"])
        np.testing.assert_array_equal(it.e["_sample"], unclustered.e["_sample"])
        np.testing.assert_allclose(it.e["_b"], expected_b, rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(it.e["V"], expected_v, rtol=1e-9, atol=1e-14)
        expected_wald = expected_b[:-1] @ np.linalg.solve(expected_v[:-1, :-1], expected_b[:-1])
        assert it.e["chi2"] == pytest.approx(expected_wald)
        assert it.e["df_m"] == len(regs)
        assert "df_r" not in it.e
        assert it.e["N_clust"] == it.e["N_g"] and it.e["clustvar"] == "g"
        assert "clusters in g)" in out.getvalue() and "P>|z|" in out.getvalue()

    explicit, _ = interpreter(data)
    run(explicit, cmd + ", i(g) re")
    np.testing.assert_array_equal(explicit.e["V"], unclustered.e["V"])


@pytest.mark.parametrize("line", [
    "xtreg y x1 x2, fe",
    "xtreg y x1 x2, be",
    "xtreg y x1 x2, mle",
    "xtreg y x1 x2, pa",
    "xtreg y x1 x2, cluster(g)",
    "xtreg y x1 x2, robust(g)",
    "xtreg y x1 x2, robust vce(cluster g)",
    "xtreg y x1 x2, vce(robust)",
    "xtreg y x1 x2, vce(cluster t)",
    "xtreg y x1 x2, vce(cluster g t)",
    "xtreg y x1 x2, vce(clu g)",
    "xtreg y x1 x2, i(t) vce(cluster g)",
    "xtreg y x1 x2, i() robust",
    "xtreg y x1 x2, fe robust",
    "xtreg y x1 x2, fe i(g) vce(cluster g)",
    "xtreg y x1 x2, re theta",
    "xtreg y x1 x2, sa",
    "xtreg y x1 x2, level(90)",
    "xtreg y x1 x2 [aweight = x2]",
    "xtreg y",
    "xtreg y L.x1",
    "xtreg y L2.x1, robust",
    "xtreg y F.x1, robust",
])
def test_unwitnessed_forms_are_refused(line):
    it, out = interpreter(small_panel())
    with pytest.raises(Unsupported):
        run(it, line)
    assert "Random-effects" not in out.getvalue()


def test_no_declared_panel_is_refused():
    it, _ = interpreter(small_panel(), xtset=None)
    with pytest.raises(Unsupported):
        run(it, "xtreg y x1")
    with pytest.raises(Unsupported, match=r"i\(\) requires the declared panel"):
        run(it, "xtreg y x1, i(g) re vce(cluster g)")
    data = small_panel()
    data["row"] = np.arange(len(data["g"]), dtype=float)
    it, _ = interpreter(data, xtset="tsset row")
    with pytest.raises(Unsupported):
        run(it, "xtreg y x1")


def test_conventional_re_explicit_panel_is_command_local():
    data = small_panel()
    data["place"] = data["g"].copy()
    data["place"][0] = SYSMISS
    data["alternate"] = (data["g"] + 1) // 2
    it, out = interpreter(data, xtset=None)

    run(it, "xtreg y x1, i(place)")
    mask = data["place"] < SYSMISS
    expected_b, expected_v, _, _ = reference({key: value[mask] for key, value in data.items()}, ["x1"])
    np.testing.assert_array_equal(it.e["_sample"], mask)
    np.testing.assert_allclose(it.e["_b"], expected_b)
    np.testing.assert_allclose(it.e["V"], expected_v)
    assert it.e["N_g"] == 40
    assert it.ds.time_declaration is None
    with pytest.raises(Unsupported, match="without a declared panel"):
        run(it, "xtreg y x1")

    run(it, "xtreg y x1, re i(alternate)")
    control, _ = interpreter(data, xtset="xtset alternate")
    run(control, "xtreg y x1")
    np.testing.assert_array_equal(it.e["_sample"], np.ones(len(mask), dtype=bool))
    np.testing.assert_array_equal(it.e["_b"], control.e["_b"])
    np.testing.assert_array_equal(it.e["V"], control.e["V"])
    assert it.e["N_g"] == 20
    assert it.ds.time_declaration is None
    assert "Group variable: place" in out.getvalue()
    assert "Group variable: alternate" in out.getvalue()


@pytest.mark.parametrize("options", ["", ", robust"])
def test_collinear_regressors_are_refused(options):
    data = small_panel()
    data["dup"] = 2 * data["x1"]
    it, out = interpreter(data)
    with pytest.raises(Unsupported, match="collinear"):
        run(it, "xtreg y x1 dup" + options)
    assert "Random-effects" not in out.getvalue()


def test_full_rank_design_with_rank_deficient_cluster_covariance_is_refused():
    data = dict(g=np.repeat([1, 2, 3], 4), t=np.tile([1, 2, 3, 4], 3))
    data["x"] = np.tile([-1, 0, 0, 1], 3) + data["g"]
    data["z"] = np.tile([0, -1, 1, 0], 3)
    data["y"] = (3 * data["x"] + data["z"] + np.repeat([0, 6, 0], 4)
                 + np.tile([1, -1, -1, 1], 3))
    normal, _ = interpreter(data)
    run(normal, "xtreg y x z")
    it, out = interpreter(data)
    with pytest.raises(Unsupported, match="rank-deficient panel-clustered covariance"):
        run(it, "xtreg y x z, robust")
    assert not it.e and "Random-effects" not in out.getvalue()


def test_dependent_cluster_scores_with_more_clusters_than_coefficients_are_refused():
    data = dict(g=np.repeat(np.arange(1, 9), 4), t=np.tile([1, 2, 3, 4], 8))
    data["x"] = np.tile([-1, 0, 0, 1], 8) + data["g"]
    data["z"] = np.tile([0, -1, 1, 0], 8)
    # z is orthogonal to both the other regressor and the residual inside every panel.
    data["y"] = (3 * data["x"] + data["z"] + (data["g"] - 4.5) ** 2
                 + np.tile([1, -1, -1, 1], 8))
    normal, _ = interpreter(data)
    run(normal, "xtreg y x z")
    it, out = interpreter(data)
    with pytest.raises(Unsupported, match="rank-deficient panel-clustered covariance"):
        run(it, "xtreg y x z, robust")
    assert not it.e and "Random-effects" not in out.getvalue()


def test_non_positive_group_variance_is_refused():
    rng = np.random.default_rng(3)
    n, periods = 60, 3
    data = dict(g=np.repeat(np.arange(1, n + 1), periods).astype(float),
                t=np.tile(np.arange(1, periods + 1), n).astype(float))
    # the group means of y vary less than independent noise would: alternate the sign inside each group
    data["y"] = np.tile([1.0, -1.0, 0.0], n) + 0.01 * rng.normal(size=n * periods)
    data["x"] = rng.normal(size=n * periods)
    it, out = interpreter(data)
    with pytest.raises(Unsupported):
        run(it, "xtreg y x")
    assert "Random-effects" not in out.getvalue()


def test_missing_outcome_and_empty_sample():
    it, _ = interpreter(small_panel())
    with pytest.raises(StataError) as exc:
        run(it, "xtreg y x1 if t > 100")
    assert exc.value.rc == 2000
    data = small_panel()
    data["s"] = np.where(data["g"] < 0, 1.0, 0.0)
    data["s"] = SYSMISS * np.ones(len(data["g"]))
    it, _ = interpreter(data)
    with pytest.raises(StataError):
        run(it, "xtreg y s")


def test_missing_time_value_in_the_sample_is_refused():
    data = small_panel()
    data["t"] = data["t"].copy()
    data["t"][3] = SYSMISS
    it, out = interpreter(data)
    with pytest.raises(Unsupported):
        run(it, "xtreg y x1 x2")
    assert "Random-effects" not in out.getvalue()
    # the same row outside the sample (missing outcome) does not stop the command
    data["y"] = data["y"].copy()
    data["y"][3] = SYSMISS
    it, out = interpreter(data)
    run(it, "xtreg y x1 x2")
    assert "Random-effects GLS regression" in out.getvalue()


@pytest.mark.parametrize("word", ["xtr", "xtre"])
def test_no_abbreviation(word):
    it, out = interpreter(small_panel())
    with pytest.raises((Unsupported, StataError)):
        run(it, f"{word} y x1 x2")
    assert "Random-effects" not in out.getvalue()


def _clustered_table_names(linesize):
    data = balanced_panel()
    data = {"g": data["g"], "t": data["t"], "outcome_score": data["y"], "long_regressor_x": data["x"], "z": data["z"]}
    it, out = interpreter(data)
    it.exec_line(f"set linesize {linesize}")
    out.truncate(0)
    out.seek(0)
    it.exec_line("xtreg outcome_score long_regressor_x z, robust")
    lines = out.getvalue().splitlines()
    header = next(line for line in lines if "|" in line and ("Coef" in line or "Coefficient" in line))
    rule = next(line for line in lines if set(line) == {"-"})
    rows = [line.split("|")[0] for line in lines if "|" in line]
    return header.split("|")[0], len(rule), rows


def test_thirteen_character_outcome_sets_the_name_column_when_longer_names_are_cut():
    # HWMZII at linesize 80: a 13-character outcome keeps its full name and a 79-column table; longer
    # regressor names are cut to 13 (first 11, `~`, last). Invented names here.
    head, rule, rows = _clustered_table_names(80)
    assert head == "outcome_score "
    assert rule == 79
    assert "long_regres~x " in rows
    assert all(len(row) == 14 for row in rows)


def test_thirteen_character_outcome_falls_back_to_twelve_when_the_table_would_reach_the_line():
    head, rule, rows = _clustered_table_names(79)
    assert head == "outcome_sc~e "
    assert rule == 78
    assert "long_regre~x " in rows
