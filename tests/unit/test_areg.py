"""areg: numbers against an independent reference, layout, omission, factor levels, stored results, refusals.

Independent reference (tests/unit/areg_reference.py, numpy only, no code shared with engine/ose): the least-squares
fit with one explicit indicator per absorbed category, the constant as a linear combination of the full-model
coefficients, and its own robust and cluster sandwiches. The engine uses the within transformation.
All data below are invented.
"""
import io
import re
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from areg_reference import reference  # noqa: E402
from ose import commands  # noqa: E402,F401
from ose.dataset import Dataset, Variable  # noqa: E402
from ose.errors import Unsupported  # noqa: E402
from ose.interp import Interp  # noqa: E402
from ose.missing import SYSMISS  # noqa: E402

GROUPS = 12


def make_data(seed=7, n=240, single=False, finer=False):
    """y on x1, x2, a factor f, and `inv` (constant within each absorbed category g). Every category spans at least
    two clusters c unless `finer` (each cluster then lies inside one category: the clusters are finer than the
    categories). `single` leaves category 12 with one row."""
    rng = np.random.default_rng(seed)
    g = (np.arange(n) % GROUPS + 1).astype(float)
    if single:
        g[g == GROUPS] = 1.0
        g[0] = GROUPS
    if finer:
        c = g * 10 + (np.arange(n) // GROUPS) % 3
    else:
        c = (np.arange(n) % 17 + 1).astype(float)
    effect = rng.normal(scale=0.9, size=GROUPS + 1)
    x1 = rng.normal(size=n) + 0.3 * g / GROUPS
    x2 = (rng.random(n) < 0.45).astype(float)
    f = rng.integers(1, 4, size=n).astype(float)
    inv = 2.5 * g - 7.0
    y = 1.5 + 0.6 * x1 - 0.8 * x2 + 0.35 * (f == 2) - 0.2 * (f == 3) + effect[g.astype(int)] + rng.normal(size=n)
    w = rng.uniform(0.5, 2.0, size=n)
    return dict(g=g, c=c, x1=x1, x2=x2, f=f, inv=inv, y=y, w=w)


def interpreter(data, quiet=False):
    out = io.StringIO()
    it = Interp(out=out)
    it.ds = Dataset([Variable(name, "double", np.asarray(val, dtype=float)) for name, val in data.items()])
    return it, out


def run(it, out, line):
    out.seek(0)
    out.truncate()
    it.exec_line(line)
    return out.getvalue()


def dummies(f):
    return np.column_stack([(f == lv).astype(float) for lv in (2.0, 3.0)])


def check_against_reference(e, ref, *, column_names):
    """Every stored statistic equals the reference to 1e-9 (relative); returns the largest relative difference."""
    keep = ref["keep"]
    idx = keep + [len(column_names)]
    rel = lambda a, b: float(np.max(np.abs(np.asarray(a) - np.asarray(b)) / np.maximum(np.abs(b), 1e-12)))
    worst = {
        "b": rel(e["_b"][idx], ref["b"]),
        "se": rel(np.sqrt(np.diag(e["V"]))[idx], ref["se"]),
        "F": rel(e["F"], ref["F"]),
        "r2": rel(e["r2"], ref["r2"]),
        "r2_a": rel(e["r2_a"], ref["r2_a"]),
        "rmse": rel(e["rmse"], ref["rmse"]),
        "df_r": rel(e["df_r"], ref["df_t"]),
    }
    for name, value in worst.items():
        assert value < 1e-9, (name, value)
    return worst


@pytest.mark.parametrize("kind", ["robust", "cluster"])
@pytest.mark.parametrize("shape", ["plain", "single", "category-in-one-cluster", "clusters-in-categories"])
def test_matches_the_indicator_regression(kind, shape):
    data = make_data(single=shape == "single", finer=shape == "clusters-in-categories")
    if shape == "category-in-one-cluster":
        # Category 3 lies inside one cluster, the others span several: a partly nested fit.
        data["c"] = np.where(data["g"] == 3, 99.0, data["c"])
    it, out = interpreter(data)
    option = "robust" if kind == "robust" else "cluster(c)"
    it.exec_line(f"quietly areg y x1 x2 inv i.f, absorb(g) {option}")
    x = np.column_stack([data["x1"], data["x2"], data["inv"], dummies(data["f"])])
    ref = reference(x, data["y"], data["g"], data["c"] if kind == "cluster" else None)
    e = it.e
    assert ref["keep"] == [0, 1, 3, 4]                       # inv is explained by the absorbed categories
    assert [c.omitted for c in e["_cols"]] == [False, False, True, False, False]
    check_against_reference(e, ref, column_names=e["_colnames"][:-1])
    assert e["cmd"] == "areg" and e["absvar"] == "g" and e["N"] == 240
    assert e["df_a"] == 240 - 4 - GROUPS
    assert e["df_r"] == (e["df_a"] if kind == "robust" else len(np.unique(data["c"])) - 1)


def test_categories_nested_in_coarser_clusters_still_refuse():
    data = make_data()
    data["c"] = np.floor((data["g"] - 1) / 4)               # three coarse clusters, each holding four categories
    it, out = interpreter(data)
    with pytest.raises(Unsupported, match="nested in a cluster that holds several categories"):
        it.exec_line("areg y x1 x2, absorb(g) cluster(c)")
    # The same data without clustering is fine.
    it.exec_line("quietly areg y x1 x2, absorb(g) robust")
    assert it.e["cmd"] == "areg"


@pytest.mark.parametrize("groups", [12, 150])
def test_absorbing_the_cluster_variable_matches_the_indicator_regression(groups):
    """absorb(g) cluster(g): one category per cluster (4YXPHO: 21 blocks, 293 to 1,282). Rows per category vary."""
    rng = np.random.default_rng(5)
    g = np.repeat(np.arange(1, groups + 1), 3 + np.arange(groups) % 4).astype(float)
    n = len(g)
    x1, x2 = rng.normal(size=n), (rng.random(n) < 0.5).astype(float)
    y = 0.4 * x1 - 0.7 * x2 + rng.normal(size=groups + 1)[g.astype(int)] + rng.normal(size=n)
    it, out = interpreter(dict(g=g, x1=x1, x2=x2, y=y))
    text = run(it, out, "areg y x1 x2, absorb(g) cluster(g)")
    ref = reference(np.column_stack([x1, x2]), y, g, g)
    check_against_reference(it.e, ref, column_names=["x1", "x2"])
    assert f"(Std. Err. adjusted for {groups} clusters in g)" in text
    assert it.e["df_r"] == groups - 1 and it.e["df_a"] == n - 2 - groups


def test_the_two_small_sample_conventions_differ_and_the_counted_one_is_built():
    data = make_data()
    x = np.column_stack([data["x1"], data["x2"]])
    counted = reference(x, data["y"], data["g"], data["c"], "counted")
    uncounted = reference(x, data["y"], data["g"], data["c"], "uncounted")
    it, out = interpreter(data)
    it.exec_line("quietly areg y x1 x2, absorb(g) cluster(c)")
    engine_se = np.sqrt(np.diag(it.e["V"]))
    assert np.allclose(engine_se, counted["se"], rtol=1e-9)
    assert not np.allclose(engine_se, uncounted["se"], rtol=1e-4)


def test_if_and_in_select_the_sample():
    data = make_data()
    it, out = interpreter(data)
    it.exec_line("quietly areg y x1 f if x2 == 1 & x1 > -1, absorb(g) robust")
    m = (data["x2"] == 1) & (data["x1"] > -1)
    ref = reference(np.column_stack([data["x1"][m], data["f"][m]]), data["y"][m], data["g"][m])
    check_against_reference(it.e, ref, column_names=["x1", "f"])
    assert it.e["N"] == m.sum()
    it.exec_line("quietly areg y x1 x2 in 21/200, absorb(g) cluster(c)")
    sl = slice(20, 200)
    ref = reference(np.column_stack([data["x1"][sl], data["x2"][sl]]), data["y"][sl], data["g"][sl], data["c"][sl])
    check_against_reference(it.e, ref, column_names=["x1", "x2"])
    assert it.e["N"] == 180


def test_missing_values_drop_rows_of_any_variable_used():
    data = make_data()
    data["x1"][[3, 50]] = SYSMISS
    data["g"][[8]] = SYSMISS
    data["c"][[20]] = SYSMISS
    it, out = interpreter(data)
    it.exec_line("quietly areg y x1 x2, absorb(g) cluster(c)")
    m = np.ones(240, dtype=bool)
    m[[3, 50, 8, 20]] = False
    ref = reference(np.column_stack([data["x1"][m], data["x2"][m]]), data["y"][m], data["g"][m], data["c"][m])
    check_against_reference(it.e, ref, column_names=["x1", "x2"])
    assert it.e["N"] == 236


def test_factor_level_with_no_row_after_missing_values_is_shown_empty():
    """A level that only rows with a missing outcome carry is a level of `i.f` (the `if` keeps those rows), so the
    table lists it as (empty) and notes it. A level the `if` removes does not appear."""
    data = make_data()
    data["f"][5] = 4.0
    data["f"][77] = 4.0
    data["y"][[5, 77]] = SYSMISS
    it, out = interpreter(data)
    text = run(it, out, "areg y x1 i.f if x2 < 2, absorb(g) robust")
    assert "note: 4.f omitted because of collinearity" in text
    assert any(l.split("|")[0].strip() == "4" and l.rstrip().endswith("|          0  (empty)")
               for l in text.split("\n"))
    assert [c.name for c in it.e["_cols"]] == ["x1", "2.f", "3.f", "4.f"]
    assert [c.omitted for c in it.e["_cols"]] == [False, False, False, True]
    assert it.e["_cols"][3].status == "empty"
    keep = np.ones(240, dtype=bool)
    keep[[5, 77]] = False
    ref = reference(np.column_stack([data["x1"][keep], dummies(data["f"][keep]), (data["f"][keep] == 4)]),
                    data["y"][keep], data["g"][keep])
    assert ref["keep"] == [0, 1, 2]
    check_against_reference(it.e, ref, column_names=["x1", "2.f", "3.f", "4.f"])
    # With the `if` removing those rows, level 4 is not a level of the fit at all.
    text = run(it, out, "areg y x1 i.f if f < 4, absorb(g) robust")
    assert "4.f" not in text and "(empty)" not in text


def test_a_factor_with_one_level_in_the_sample_is_omitted_with_a_note():
    data = make_data()
    it, out = interpreter(data)
    text = run(it, out, "areg y x1 i.f if f == 3, absorb(g) robust")
    lines = text.split("\n")
    assert "note: 3.f omitted because of collinearity" in lines
    assert any(l.rstrip().endswith("3.f |          0  (omitted)") for l in lines)
    assert [c.name for c in it.e["_cols"]] == ["x1", "3.f"]


def joint_data(seed=7):
    """Invented: 40 categories g; odd ones hold v == 1 only, even ones mix v = 2, 3, 4. So 2.v + 3.v + 4.v is
    constant within every category (explained by the absorbed categories together), while each indicator alone
    varies inside the mixed ones."""
    rng = np.random.default_rng(seed)
    g = np.repeat(np.arange(1, 41), 6).astype(float)
    v = np.where(g % 2 == 0, rng.integers(2, 5, size=g.size), 1).astype(float)
    x = rng.normal(size=g.size)
    y = np.choose(v.astype(int) - 1, [0.0, 1.0, 2.5, 4.0]) + 0.7 * x + 0.3 * g + rng.normal(size=g.size)
    return dict(g=g, v=v, x=x, y=y, x2=2 * x)


@pytest.mark.parametrize("prefix", ["", "quietly "])
@pytest.mark.parametrize("option", ["robust", "cluster(g)"])
def test_regressors_collinear_only_together_with_the_categories_refuse(prefix, option):
    """Which of 2.v, 3.v, 4.v is omitted is not derived (4YXPHO's log omits a lower-numbered one). The choice sets
    the others' coefficients: omitting 4.v gives 3.v = b3 - b4, omitting 2.v gives 3.v = b3 - b2, which differ in
    sign here. Neither may print, and no e() is left for a later command to show."""
    data = joint_data()
    it, out = interpreter(data)
    with pytest.raises(Unsupported, match="collinear only together with the absorbed categories"):
        it.exec_line(f"{prefix}areg y x i.v, absorb(g) {option}")
    assert it.e.get("cmd") != "areg"
    # The two parameterizations really disagree in sign on the shared row 3.v (independent reference fits).
    d = {lv: (data["v"] == lv).astype(float) for lv in (2.0, 3.0, 4.0)}
    omit4 = reference(np.column_stack([data["x"], d[2.0], d[3.0]]), data["y"], data["g"])["b"][2]
    omit2 = reference(np.column_stack([data["x"], d[3.0], d[4.0]]), data["y"], data["g"])["b"][1]
    assert omit4 * omit2 < 0


def test_omissions_with_one_determined_choice_still_print():
    """An indicator constant within every category (1.v under base 4) and a regressor collinear with an earlier one
    before absorbing (x2 = 2x, the varlist-order rule) leave no choice; those fits print as before."""
    data = joint_data()
    it, out = interpreter(data)
    text = run(it, out, "areg y x ib4.v, absorb(g) robust")
    assert "note: 1.v omitted because of collinearity" in text
    assert [c.omitted for c in it.e["_cols"]] == [False, True, False, False]
    text = run(it, out, "areg y x x2 i.v if v < 3, absorb(g) robust")
    assert "note: x2 omitted because of collinearity" in text and "note: 2.v omitted because of collinearity" in text
    assert [c.omitted for c in it.e["_cols"]] == [False, True, True]


def test_value_labels_are_not_used_for_level_names_and_are_restored():
    data = make_data()
    it, out = interpreter(data)
    it.ds.value_labels["fl"] = {1: "low", 2: "mid", 3: "high"}
    it.ds.var("f").vlabel = "fl"
    text = run(it, out, "areg y x1 i.f, absorb(g) robust")
    rows = [l for l in text.split("\n") if "|" in l]
    assert any(l.startswith("           f |") for l in rows)
    assert any(l.split("|")[0].strip() == "2" for l in rows) and "mid" not in text and "high" not in text
    assert it.ds.var("f").vlabel == "fl"


def test_header_table_and_footer_layout():
    data = make_data()
    it, out = interpreter(data)
    text = run(it, out, "areg y x1 x2, absorb(g) cluster(c)")
    ref = reference(np.column_stack([data["x1"], data["x2"]]), data["y"], data["g"], data["c"])
    lines = text.split("\n")
    k, df = ref["k"], ref["df_t"]
    title = "Linear regression, absorbing indicators"
    assert lines[0] == ""
    assert lines[1] == f"{title:<50}{'Number of obs':<16}={240:>11}"
    assert lines[2] == " " * 50 + f"F({k:4d},{df:7d}) ={ref['F']:11.2f}"
    assert lines[3] == " " * 50 + f"{'Prob > F':<16}={ref['p']:11.4f}"
    assert lines[4] == " " * 50 + f"{'R-squared':<16}={ref['r2']:11.4f}"
    assert lines[5] == " " * 50 + f"{'Adj R-squared':<16}={ref['r2_a']:11.4f}"
    assert lines[6] == " " * 50 + f"{'Root MSE':<16}={ref['rmse']:11.4f}"
    assert lines[7] == ""
    assert lines[8] == f"(Std. Err. adjusted for {len(np.unique(data['c']))} clusters in c)".rjust(78)
    assert lines[9] == "-" * 78
    assert lines[10] == " " * 13 + "|" + " " * 15 + "Robust"
    assert lines[11] == f"{'y':>12} |      Coef.   Std. Err.      t    P>|t|     [95% Conf. Interval]"
    assert lines[12] == "-" * 13 + "+" + "-" * 64
    assert lines[-3] == "-" * 13 + "+" + "-" * 64                    # the rule above the absorbed variable
    footer = f"{'g':>12} |   absorbed" + f"({GROUPS} categories)".rjust(78 - len(f"{'g':>12} |   absorbed"))
    assert lines[-2] == footer and len(footer) == 78
    assert lines[-1] == ""                                           # the table has no closing rule
    # Coefficient rows: estimate, standard error, t, P, interval from the reference.
    row = lines[13].split("|")[1].split()
    assert float(row[0]) == pytest.approx(ref["b"][0], abs=5e-7 + 1e-6 * abs(ref["b"][0]))
    assert float(row[1]) == pytest.approx(ref["se"][0], rel=1e-5)


def test_robust_title_has_no_cluster_note():
    it, out = interpreter(make_data())
    text = run(it, out, "areg y x1, absorb(g) vce(robust)")
    assert "adjusted for" not in text and text.split("\n")[1].startswith("Linear regression, absorbing indicators")


@pytest.mark.parametrize("form", ["vce(cluster c)", "vce(clu c)", "cl(c)", "clus(c)", "robust cluster(c)"])
def test_cluster_spellings_give_the_same_fit(form):
    data = make_data()
    it, out = interpreter(data)
    it.exec_line(f"quietly areg y x1 x2, a(g) {form}")
    ref = reference(np.column_stack([data["x1"], data["x2"]]), data["y"], data["g"], data["c"])
    check_against_reference(it.e, ref, column_names=["x1", "x2"])
    assert it.e["vce"] == "cluster" and it.e["clustvar"] == "c"


@pytest.mark.parametrize("form", ["robust", "vce(robust)", "vce(r)", "rob"])
def test_robust_spellings_give_the_same_fit(form):
    data = make_data()
    it, out = interpreter(data)
    it.exec_line(f"quietly areg y x1 x2, absorb(g) {form}")
    assert it.e["vce"] == "robust"
    assert it.e["df_r"] == 240 - 2 - GROUPS


def test_stored_results():
    data = make_data()
    it, out = interpreter(data)
    it.exec_line("quietly areg y x1 x2, absorb(g) cluster(c)")
    e = it.e
    for key in ("cmd", "depvar", "absvar", "N", "r2", "r2_a", "rmse", "F", "df_m", "df_r", "df_a", "rss", "mss",
                "N_clust", "clustvar"):
        assert key in e, key
    assert (e["cmd"], e["depvar"], e["absvar"], e["N_clust"], e["clustvar"]) == ("areg", "y", "g", 17.0, "c")
    assert e["df_m"] == 2 and e["df_a"] == 240 - 2 - GROUPS and e["k_absorb"] == GROUPS
    assert e["mss"] + e["rss"] == pytest.approx(np.sum((data["y"] - data["y"].mean()) ** 2), rel=1e-12)
    assert run(it, out, "display e(cmd)").strip() == "areg"
    assert run(it, out, "display e(absvar)").strip() == "g"
    assert run(it, out, "display e(N)").strip() == "240"
    for key in ("df_a", "k_absorb", "mss"):        # stored for the engine; no log shows what these names hold
        with pytest.raises(Unsupported, match=f"e\\({key}\\) is not pinned"):
            it.exec_line(f"display e({key})")
    assert float(run(it, out, "display _b[x1]")) == pytest.approx(e["_b"][0], abs=5e-7)


def test_quiet_fit_prints_nothing():
    it, out = interpreter(make_data())
    assert run(it, out, "quietly areg y x1 x2, absorb(g) robust") == ""


REFUSALS = [
    ("areg y x1, absorb(g)", "without a variance option"),
    ("areg y x1 [aw=w], absorb(g) robust", "with weights"),
    ("areg y x1 [pw=w], absorb(g) robust", "with weights"),
    ("bysort f: areg y x1, absorb(g) robust", "by prefix with areg"),
    ("areg y x1, absorb(g c) robust", "several absorbed variables"),
    ("areg y x1, robust", "without absorb()"),
    ("areg y x1, absorb(g) robust level(90)", "areg option level"),
    ("areg y x1, absorb(g) robust noconstant", "areg option noconstant"),
    ("areg y x1, absorb(g) robust nocons", "areg option nocons"),
    ("areg y x1, absorb(g) robust small", "areg option small"),
    ("areg y x1, absorb(g) robust hascons", "areg option hascons"),
    ("areg y x1, absorb(g) vce(bootstrap)", "areg vce(bootstrap)"),
    ("areg y x1, absorb(g) vce(cluster g c)", "areg vce(cluster g c)"),
    ("areg y x1, absorb(g) cluster(c) vce(cluster x2)", "two different cluster variables"),
    ("areg y, absorb(g) robust", "an outcome and regressors"),
    ("areg y L.x1, absorb(g) robust", "time-series operators"),
]


@pytest.mark.parametrize("line,fragment", REFUSALS)
def test_refusals_by_name(line, fragment):
    it, out = interpreter(make_data())
    with pytest.raises(Unsupported, match=re.escape(fragment)):
        it.exec_line(line)


def one_cluster_data(seed=3, groups=40):
    """Invented: absorb(g) cluster(g) with `z` varying only inside category 1. The normal equation for z then makes
    category 1's score for z zero, and every other category's is zero too (z has no within part there), so the
    cluster covariance of the slopes has rank K - 1 while every standard error stays positive."""
    rng = np.random.default_rng(seed)
    g = np.repeat(np.arange(1, groups + 1), 5).astype(float)
    n = g.size
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    z = np.where(g == 1, rng.normal(size=n), 0.0)
    y = 0.4 * x1 - 0.6 * x2 + 0.9 * z + rng.normal(size=groups + 1)[g.astype(int)] + rng.normal(size=n)
    return dict(g=g, x1=x1, x2=x2, z=z, y=y)


def _rank(v):
    se = np.sqrt(np.diag(v))
    s = np.linalg.svd(v / np.outer(se, se), compute_uv=False)
    return int(np.count_nonzero(s > s[0] * len(s) * np.finfo(float).eps))


def test_a_singular_cluster_covariance_prints_f_as_a_dot_with_the_rank():
    """4YXPHO prints `F(r, df) = .` and `Prob > F = .` in six clustered blocks whose slope covariance has rank r < K
    (r = K - 1 in five, K - 2 in one), and its Root MSE divides by N - r - G there while Adj R-squared and the standard
    errors keep N - K - G. Here the rank is taken from the independent reference's covariance, not the engine's."""
    data = one_cluster_data()
    it, out = interpreter(data)
    text = run(it, out, "areg y x1 x2 z, absorb(g) cluster(g)")
    x = np.column_stack([data["x1"], data["x2"], data["z"]])
    ref = reference(x, data["y"], data["g"], data["g"])
    n, k, groups = 200, 3, 40
    r = _rank(ref["v_slopes"])
    assert r == k - 1
    lines = text.split("\n")
    assert lines[2] == " " * 50 + f"F({r:4d},{groups - 1:7d}) =          ."
    assert lines[3] == " " * 50 + f"{'Prob > F':<16}=          ."
    assert lines[5] == " " * 50 + f"{'Adj R-squared':<16}={ref['r2_a']:11.4f}"
    rmse = np.sqrt(ref["rss"] / (n - r - groups))
    assert lines[6] == " " * 50 + f"{'Root MSE':<16}={rmse:11.4f}"
    assert f"{rmse:.4f}" != f"{ref['rmse']:.4f}"          # the two divisors print differently on this fit
    e = it.e
    assert e["F"] == SYSMISS and e["df_m"] == r and e["rmse"] == pytest.approx(rmse, rel=1e-12)
    rel = lambda a, b: float(np.max(np.abs(np.asarray(a) - np.asarray(b)) / np.abs(b)))
    assert rel(e["_b"], ref["b"]) < 1e-9 and rel(np.sqrt(np.diag(e["V"])), ref["se"]) < 1e-9
    assert e["r2_a"] == pytest.approx(ref["r2_a"], rel=1e-12)
    for row in lines[13:16]:                                   # x1, x2, z print a full row each
        assert len(row.split("|")[1].split()) == 6


def test_a_full_rank_cluster_fit_keeps_its_f():
    data = one_cluster_data()
    it, out = interpreter(data)
    text = run(it, out, "areg y x1 x2, absorb(g) cluster(g)")
    ref = reference(np.column_stack([data["x1"], data["x2"]]), data["y"], data["g"], data["g"])
    assert _rank(ref["v_slopes"]) == 2
    assert text.split("\n")[2] == " " * 50 + f"F({2:4d},{39:7d}) ={ref['F']:11.2f}"
    assert it.e["df_m"] == 2 and it.e["rmse"] == pytest.approx(ref["rmse"], rel=1e-12)


def test_a_singular_robust_covariance_refuses():
    """A two-row category whose rows differ only in `d` fits both rows exactly, so their residuals are zero and the
    robust covariance loses d's direction. No open log prints a robust fit like that."""
    data = make_data()
    data["g"] = np.where(np.arange(240) < 2, 99.0, data["g"])
    data["d"] = np.where(np.arange(240) == 0, 1.0, 0.0)
    it, out = interpreter(data)
    for prefix in ("", "quietly "):
        with pytest.raises(Unsupported, match="singular robust covariance"):
            it.exec_line(f"{prefix}areg y x1 x2 d, absorb(g) robust")


def test_more_regressors_than_clusters_minus_one_refuses():
    data = make_data()
    data["c"] = ((np.arange(240) // 5) % 3 + 1).astype(float)   # 3 clusters, 4 regressors
    data["z1"], data["z2"] = data["x1"] ** 2, data["x1"] * data["x2"]
    it, out = interpreter(data)
    with pytest.raises(Unsupported, match="more regressors than clusters minus one"):
        it.exec_line("areg y x1 x2 z1 z2, absorb(g) cluster(c)")


def many_categories(groups, per=3, seed=11):
    """`groups` absorbed categories of `per` rows each, 29 clusters spanning them, two regressors."""
    rng = np.random.default_rng(seed)
    n = groups * per
    g = (np.arange(n) % groups + 1).astype(float)
    c = (np.arange(n) // 2 % 29 + 1).astype(float)
    x1, x2 = rng.normal(size=n), (rng.random(n) < 0.4).astype(float)
    y = 0.5 * x1 - x2 + rng.normal(scale=0.8, size=groups + 1)[g.astype(int)] + rng.normal(size=n)
    return dict(g=g, c=c, x1=x1, x2=x2, y=y)


@pytest.mark.parametrize("groups", [10, 99, 100, 150, 999, 1282])
@pytest.mark.parametrize("option", ["robust", "cluster(c)"])
def test_printed_footer_for_two_and_three_digit_category_counts(groups, option):
    """The count sits in brackets right-aligned to the table's right edge, so only its opening bracket moves with the
    number of digits; the stub, `absorbed` and the table width do not."""
    data = many_categories(groups)
    it, out = interpreter(data)
    text = run(it, out, f"areg y x1 x2, absorb(g) {option}")
    lines = text.split("\n")
    rule, footer = lines[-3], lines[-2]
    assert rule == "-" * 13 + "+" + "-" * 64 and len(footer) == len(rule)
    head = f"{'g':>12} |   absorbed"
    assert footer == head + f"({len(np.unique(data['g'])):d} categories)".rjust(len(rule) - len(head))
    assert footer.endswith(f"({groups} categories)") and footer.index("(") == len(rule) - len(f"({groups} categories)")
    assert lines[-1] == ""
    assert it.e["k_absorb"] == groups
    if groups <= 200:       # the indicator regression has one column per category: slow beyond a few hundred
        ref = reference(np.column_stack([data["x1"], data["x2"]]), data["y"], data["g"],
                        data["c"] if option != "robust" else None)
        check_against_reference(it.e, ref, column_names=it.e["_colnames"][:-1])


def test_ten_thousand_categories_are_still_refused_in_a_printed_fit():
    """No log with data shows the footer for a 5-digit category count in a printed fit; 4-digit counts print."""
    it, out = interpreter(many_categories(10000, per=2))
    with pytest.raises(Unsupported, match="more than 9999 absorbed categories"):
        it.exec_line("areg y x1 x2, absorb(g) robust")
    it.exec_line("quietly areg y x1 x2, absorb(g) robust")      # a quiet fit prints no footer, built for any count
    assert it.e["k_absorb"] == 10000


def test_printed_footer_needs_ten_or_more_categories():
    data = make_data()
    data["g"] = (np.arange(240) % 5 + 1).astype(float)
    it, out = interpreter(data)
    with pytest.raises(Unsupported, match="fewer than 10 or more than 9999 absorbed categories"):
        it.exec_line("areg y x1, absorb(g) robust")
    it.exec_line("quietly areg y x1, absorb(g) robust")         # a quiet fit prints no footer
    assert it.e["k_absorb"] == 5


def test_cluster_count_prints_without_thousands_separator():
    """4YXPHO prints `1282 clusters` (4 digits, no separator)."""
    data = many_categories(12, per=200)
    data["c"] = (np.arange(2400) // 2 + 1).astype(float)        # 1200 clusters of two rows, spanning the categories
    it, out = interpreter(data)
    text = run(it, out, "areg y x1 x2, absorb(g) cluster(c)")
    assert "(Std. Err. adjusted for 1200 clusters in c)" in text and "1,200" not in text


def test_no_observations_and_every_regressor_omitted():
    it, out = interpreter(make_data())
    with pytest.raises(Exception, match="no observations"):
        it.exec_line("areg y x1 if x1 > 100, absorb(g) robust")
    with pytest.raises(Unsupported, match="every regressor omitted"):
        it.exec_line("areg y inv, absorb(g) robust")


def test_outcome_string_is_a_type_mismatch():
    data = make_data()
    it, out = interpreter(data)
    it.ds.vars.append(Variable("s", "str5", np.array(["a"] * 240, dtype=object)))
    with pytest.raises(Exception, match="type mismatch"):
        it.exec_line("areg s x1, absorb(g) robust")


# --- readers of an areg fit that no log witnesses -----------------------------------------------------------------

@pytest.mark.parametrize("line,fragment", [
    ("predict yhat", "predict after areg"),
    ("predict r, residuals", "predict after areg"),
    ("predict d1, d", "predict after areg"),
    ("predict u, xbd", "predict after areg"),
    ("test x1", "test after areg"),
    ("testparm x1 x2", "testparm after areg"),
    ("lincom x1 + x2", "lincom after areg"),
    ("margins", "margins"),
    ("margins, dydx(x1)", "margins"),
    ("esttab m1, se", "from areg"),
    ("esttab m1 using OUT.rtf, se replace", "from areg"),
    ("esttab m1 using OUT.tex, se replace", "from areg"),
    ("coefplot m1, keep(x1)", "coefplot after areg"),
    ("coefplot, keep(x1)", "coefplot after areg"),
    ("outreg2 using OUT.txt, replace", "outreg2"),
    ("outreg, store(a)", "outreg"),
])
def test_readers_without_a_log_refuse(tmp_path, line, fragment):
    it, out = interpreter(make_data())
    it.exec_line("quietly areg y x1 x2, absorb(g) cluster(c)")
    it.exec_line("estimates store m1")
    with pytest.raises(Unsupported, match=fragment):
        it.exec_line(line.replace("OUT", str(tmp_path / "t")))


def test_the_stored_estimate_keeps_its_results():
    data = make_data()
    it, out = interpreter(data)
    it.exec_line("quietly areg y x1 x2, absorb(g) robust")
    it.exec_line("estimates store m1")
    it.exec_line("quietly areg y x1, absorb(g) robust")
    assert it.estimates["m1"]["cmd"] == "areg" and it.estimates["m1"]["df_m"] == 2 and it.e["df_m"] == 1


@pytest.mark.parametrize("name,shown", [
    ("harvestsample2006", "harvest~2006"),        # a run of four digits is kept
    ("district_share_08", "district_~08"),        # so is a run of two
    ("outcomevariable", "outcomevar~e"),         # any other name keeps its last letter
    ("wave3indicators9", "wave3indic~9"),        # one digit is the last letter
    ("exactlytwelve", "exactlytwe~e"),
    ("twelvechars_", "twelvechars_"),             # twelve characters fit
])
def test_long_names_abbreviate_in_the_table(name, shown):
    from ose.table import abbrev
    assert abbrev(name, 12, names=[name]) == shown


def test_a_long_absorbed_variable_abbreviates_against_the_variables_in_memory():
    """The absorbed-variable line uses the coefficient-table rule: `marketgroupnumbe` (not in the model) matches the
    one-character pattern of `marketgroupcode`, so two characters are kept."""
    data = make_data()
    data["marketgroupcode"] = data.pop("g")
    data["marketgroupnumbe"] = np.arange(len(data["y"]), dtype=float)
    it, out = interpreter(data)
    lines = run(it, out, "areg y x1, absorb(marketgroupcode) robust").split("\n")
    assert lines[-2].startswith(f"{'marketgro~de':>12} |   absorbed")
    it.exec_line("drop marketgroupnumbe")
    lines = run(it, out, "areg y x1, absorb(marketgroupcode) robust").split("\n")
    assert lines[-2].startswith(f"{'marketgrou~e':>12} |   absorbed")


@pytest.mark.parametrize("name", ["harvestsample20060", "harvestsamp200601"])
def test_long_names_ending_in_other_digit_runs_refuse(name):
    """Runs of five or more digits are kept after the '~' in census tables, but no open-list coefficient table
    pins how many: refused, not printed with the last digit only."""
    from ose.table import abbrev
    with pytest.raises(Unsupported, match="numeric tail"):
        abbrev(name, 12, names=[name])
    assert abbrev(name, 12) == name[:10] + "~" + name[-1]        # callers outside coefficient tables are unchanged


def test_a_long_name_in_the_table_is_abbreviated_not_widened_at_the_line_width():
    """A 13-character name makes a 79-column table, as wide as a linesize-80 line: it abbreviates."""
    data = make_data()
    data["wavedummy_abc"] = data.pop("x2")[:]
    it, out = interpreter(data)
    it.set_width(79)
    text = run(it, out, "areg y x1 wavedummy_abc, absorb(g) robust")
    assert any(l.startswith("wavedummy_~c |") or l.startswith(" wavedummy_~c |") for l in text.split("\n"))
    assert max(len(l) for l in text.split("\n")) <= 78
