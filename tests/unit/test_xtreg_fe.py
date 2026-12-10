"""xtreg, fe vce(cluster): numbers against independent references, layout, omission, stored results, refusals;
the panel setting restored by `use`; `margins, dydx() post` after `regress` and `xtreg, fe`.

Independent references, none sharing code with engine/ose/commands/xtreg.py:
  * `lsdv()` below: the least-squares dummy-variable regression (explicit group dummies, `np.linalg.lstsq`) with a
    cluster sandwich written out over groups, and its slope block scaled by the documented factor;
  * `with_constant()`: OLS of the grand-mean-shifted outcome on the grand-mean-shifted regressors and a constant,
    with the same sandwich, for the constant's standard error;
  * a `linearmodels` 7.x `PanelOLS` run in a container, pinned in docs/estimators/xtreg.md.
"""
import io
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine"))

from ose import commands  # noqa: E402,F401
from ose.commands.esttab import STARS, _coefficient_rows  # noqa: E402
from ose.commands.tsset import restore_declaration  # noqa: E402
from ose.dataset import Dataset, Variable  # noqa: E402
from ose.errors import StataError, Unsupported  # noqa: E402
from ose.interp import Interp  # noqa: E402
from ose.missing import SYSMISS  # noqa: E402


def fe_panel(seed=11, n=40, periods=6, drop=()):
    """Panel of `n` groups: x1, x2 vary within groups, inv does not; `drop` removes rows (unbalanced)."""
    rng = np.random.default_rng(seed)
    g = np.repeat(np.arange(1, n + 1), periods).astype(float)
    t = np.tile(np.arange(1, periods + 1), n).astype(float)
    u = np.repeat(rng.normal(scale=0.6, size=n), periods)
    inv = np.repeat(rng.normal(size=n), periods)
    x1 = rng.normal(size=n * periods) + 0.4 * u
    x2 = (rng.random(n * periods) < 0.4).astype(float)
    kind = np.repeat(rng.integers(1, 4, size=n), periods).astype(float)
    y = 1.0 + 0.5 * x1 - 0.7 * x2 + 0.3 * inv + 0.1 * t + u + rng.normal(scale=0.8, size=n * periods)
    d = dict(g=g, t=t, y=y, x1=x1, x2=x2, inv=inv, kind=kind)
    if drop:
        keep = np.ones(n * periods, dtype=bool)
        keep[list(drop)] = False
        d = {k: v[keep] for k, v in d.items()}
    return d


def interpreter(data, setup="xtset g t", quiet=False):
    out = io.StringIO()
    it = Interp(out=out)
    it.ds = Dataset([Variable(name, "double", np.asarray(val, dtype=float)) for name, val in data.items()])
    if setup:
        it.exec_line(setup)
    out.seek(0)
    out.truncate()
    return it, out


def lsdv(x, y, g):
    """Dummy-variable regression with cluster sandwich: slopes, V of the slopes (scaled), N, K."""
    ids = np.unique(g)
    n_obs, k = x.shape
    dummies = (g[:, None] == ids[None, :]).astype(float)
    full = np.column_stack([x, dummies])
    coef, *_ = np.linalg.lstsq(full, y, rcond=None)
    resid = y - full @ coef
    bread = np.linalg.inv(full.T @ full)
    meat = np.zeros((full.shape[1],) * 2)
    for i in ids:
        score = full[g == i].T @ resid[g == i]
        meat += np.outer(score, score)
    v = bread @ meat @ bread
    factor = len(ids) / (len(ids) - 1) * (n_obs - 1) / (n_obs - k - 1)
    return coef[:k], v[:k, :k] * factor


def with_constant(x, y, g):
    """Constant, its standard error and its covariance with the slopes: regress y - ybar_i + ybar on
    x - xbar_i + xbar and a constant."""
    ids = np.unique(g)
    n_obs, k = x.shape
    xs, ys = x.copy(), y.copy()
    for i in ids:
        m = g == i
        xs[m] = x[m] - x[m].mean(axis=0) + x.mean(axis=0)
        ys[m] = y[m] - y[m].mean() + y.mean()
    z = np.column_stack([xs, np.ones(n_obs)])
    coef, *_ = np.linalg.lstsq(z, ys, rcond=None)
    resid = ys - z @ coef
    bread = np.linalg.inv(z.T @ z)
    meat = np.zeros((k + 1, k + 1))
    for i in ids:
        score = z[g == i].T @ resid[g == i]
        meat += np.outer(score, score)
    v = bread @ meat @ bread * (len(ids) / (len(ids) - 1)) * (n_obs - 1) / (n_obs - (k + 1))
    return coef[-1], float(np.sqrt(v[-1, -1])), v[:-1, -1]


@pytest.mark.parametrize("drop", [(), (3, 17, 40, 41, 100)])
def test_matches_the_dummy_variable_regression(drop):
    data = fe_panel(drop=drop)
    it, _ = interpreter(data)
    it.exec_line("quietly xtreg y x1 x2 inv i.t, fe vce(cluster g)")   # inv varies by group only: omitted
    e = it.e
    x = np.column_stack([data["x1"], data["x2"]] + [(data["t"] == lv).astype(float) for lv in range(2, 7)])
    b, v = lsdv(x, data["y"], data["g"])
    idx = [0, 1] + list(range(3, 8))                     # skip inv (column 2)
    assert np.allclose(e["_b"][idx], b, rtol=1e-9, atol=1e-12)
    assert np.allclose(e["V"][np.ix_(idx, idx)], v, rtol=1e-8, atol=1e-14)
    cons, cons_se, cross = with_constant(x, data["y"], data["g"])
    assert e["_b"][-1] == pytest.approx(cons, rel=1e-9, abs=1e-12)
    assert np.sqrt(e["V"][-1, -1]) == pytest.approx(cons_se, rel=1e-8)
    # Lead review: the slope-constant covariance had the wrong sign (+V xm); the augmented fit gives -V xm.
    assert np.allclose(e["V"][idx, -1], cross, rtol=1e-8, atol=1e-14)
    assert e["N"] == len(data["y"]) and e["N_g"] == 40


def test_layout_and_every_printed_number():
    data = fe_panel()
    it, out = interpreter(data)
    it.exec_line("xtreg y x1 x2, fe vce(cluster g)")
    text = out.getvalue().split("\n")
    assert text[0] == ""
    assert text[1] == f"{'Fixed-effects (within) regression':<48}Number of obs     =        240"
    assert text[2] == f"{'Group variable: g':<48}Number of groups  =         40"
    assert text[4] == f"{'R-squared:':<48}Obs per group:"
    assert text[5].startswith("     Within  = ") and text[5].endswith("min =          6")
    assert text[6].endswith("avg =        6.0") and text[7].endswith("max =          6")
    assert text[9].startswith(" " * 48 + "F(2,39)") and text[9].endswith("=      " + text[9][-5:])
    assert text[10].startswith("corr(u_i, Xb)  = ") and "Prob > F" in text[10]
    assert text[12] == "(Std. err. adjusted for 40 clusters in g)".rjust(78)
    assert "Robust" in text[14] and "Coefficient  std. err.      t    P>|t|     [95% conf. interval]" in text[15]
    rows = [ln for ln in text if ln.lstrip().startswith(("x1 |", "x2 |", "_cons |"))]
    assert len(rows) == 3
    x = np.column_stack([data["x1"], data["x2"]])
    b, v = lsdv(x, data["y"], data["g"])
    first = rows[0].split("|")[1].split()
    assert float(first[0]) == pytest.approx(b[0], abs=6e-7) and float(first[1]) == pytest.approx(np.sqrt(v[0, 0]), abs=6e-7)
    assert text[-5].lstrip().startswith("sigma_u |") and text[-4].lstrip().startswith("sigma_e |")
    assert "(fraction of variance due to u_i)" in text[-3] and text[-2].startswith("-")


def test_sigma_u_is_the_standard_deviation_of_the_group_effects():
    data = fe_panel()
    it, _ = interpreter(data)
    it.exec_line("quietly xtreg y x1 x2, fe vce(cluster g)")
    e = it.e
    ids = np.unique(data["g"])
    x = np.column_stack([data["x1"], data["x2"]])
    b, _ = lsdv(x, data["y"], data["g"])
    cons = data["y"].mean() - x.mean(axis=0) @ b
    u = np.array([data["y"][data["g"] == i].mean() - x[data["g"] == i].mean(axis=0) @ b - cons for i in ids])
    assert e["sigma_u"] == pytest.approx(np.sqrt(u.var(ddof=1)), rel=1e-10)
    resid = data["y"] - x @ b
    rss = sum(float(np.sum(((data["y"] - x @ b)[data["g"] == i] - (data["y"] - x @ b)[data["g"] == i].mean()) ** 2)) for i in ids)
    assert e["sigma_e"] == pytest.approx(np.sqrt(rss / (240 - 40 - 2)), rel=1e-10)
    assert e["rho"] == pytest.approx(e["sigma_u"] ** 2 / (e["sigma_u"] ** 2 + e["sigma_e"] ** 2), rel=1e-12)
    assert len(resid) == 240


def test_collinear_columns_are_omitted_in_varlist_order():
    data = fe_panel()
    it, out = interpreter(data)
    it.exec_line("xtreg y x1 x2 x1 inv i.t, fe vce(cluster g)")
    text = out.getvalue()
    assert text.index("note: x1 omitted because of collinearity.") < text.index("note: inv omitted because of collinearity.")
    assert text.count("(omitted)") == 2 and "inv |          0  (omitted)" in text
    x = np.column_stack([data["x1"], data["x2"]] + [(data["t"] == lv).astype(float) for lv in range(2, 7)])
    b, v = lsdv(x, data["y"], data["g"])
    assert it.e["_b"][0] == pytest.approx(b[0], rel=1e-9)
    assert it.e["_b"][2] == 0 and it.e["_b"][3] == 0              # the repeated x1 and the group-level inv
    assert it.e["df_m"] == 7 and it.e["_k"] == 7


def test_missing_f_comes_from_the_rank_of_the_cluster_covariance():
    data = fe_panel(n=8, periods=6)
    it, out = interpreter(data)
    it.exec_line("xtreg y x1 x2 i.t, fe vce(cluster g)")      # 7 regressors, 8 clusters: rank at most 7... set by scores
    text = out.getvalue()
    line = next(ln for ln in text.split("\n") if "F(" in ln)
    rank = int(line.split("F(")[1].split(",")[0])
    assert rank == min(7, 8 - 1)
    # fewer clusters than regressors: the rank is the number of clusters minus one and F is missing
    data = fe_panel(n=5, periods=8)
    it, out = interpreter(data)
    it.exec_line("quietly xtreg y x1 x2 i.t, fe vce(cluster g)")
    assert it.e["df_m"] == 4 and it.e["F"] >= SYSMISS
    assert it.e["_k"] == 9


def test_quiet_fit_prints_nothing_and_stores_results():
    data = fe_panel()
    it, out = interpreter(data)
    it.exec_line("quietly xtreg y x1 x2, fe vce(cluster g)")
    assert out.getvalue() == ""
    e = it.e
    assert e["cmd"] == "xtreg" and e["model"] == "fe" and e["vce"] == "cluster" and e["clustvar"] == "g"
    assert e["_colnames"] == ["x1", "x2", "_cons"] and e["N_clust"] == 40 and e["df_r"] == 39
    assert e["_sample"].sum() == 240
    it.exec_line("estimates store m1")
    assert it.estimates["m1"]["N"] == 240


def test_quiet_unclustered_fe_keeps_singletons_and_uses_panel_df():
    # The last two rows have extreme x values and must be excluded before computing group means.
    data = dict(g=[1, 2, 2, 3, 3, 3, 2, 3], t=[1, 1, 2, 1, 2, 4, 3, 5],
                exclude=[0, 0, 0, 0, 0, 0, 1, 0], y=[1, 0, 1, 0, 0, 1, 1, SYSMISS],
                x=[6, 0, 2, 0, 1, 2, 100, 100])
    it, out = interpreter(data)
    it.exec_line('eststo, title("Invented panel"): quietly xtreg y x if exclude != 1, fe')
    assert out.getvalue() == "(est1 stored)\n"
    e = it.estimates["est1"]
    assert (e["N"], e["N_g"], e["df_r"], e["rank"]) == (6, 3, 2, 2)
    assert e["vce"] == "conventional" and "N_clust" not in e
    np.testing.assert_array_equal(e["_sample"], it.ds.var("x").data != 100)
    assert e["rss"] == pytest.approx(1 / 6)
    np.testing.assert_allclose(e["_b"], [1 / 2, -5 / 12])
    np.testing.assert_allclose(e["V"], [[1 / 48, -11 / 288], [-11 / 288, 145 / 1728]])
    cells = list(_coefficient_rows([dict(e, _fullnames=e["_colnames"])], {}, STARS,
                                   rows=["x"], b_format=".3f", se_format=".2f"))
    # t(2) gives p=.074 and one star. A normal test would give p=.00053 and three.
    assert [row[1] for row in cells] == ["0.500*", "(0.14)"]


def test_cluster_option_spelling_and_if():
    data = fe_panel()
    it, _ = interpreter(data)
    it.exec_line("quietly xtreg y x1 x2 if t > 1, fe vce(clu g)")
    a = it.e["_b"].copy()
    it.exec_line("quietly xtreg y x1 x2 if t > 1, fe cluster(g)")
    assert np.array_equal(a, it.e["_b"])
    keep = data["t"] > 1
    b, v = lsdv(np.column_stack([data["x1"], data["x2"]])[keep], data["y"][keep], data["g"][keep])
    assert np.allclose(a[:2], b, rtol=1e-9) and it.e["N"] == keep.sum()


@pytest.mark.parametrize("line", [
    "xtreg y x1 x2, fe",
    "xtreg y x1 x2, fe robust",
    "xtreg y x1 x2, fe vce(robust)",
    "xtreg y x1 x2, fe vce(cluster t)",
    "xtreg y x1 x2, fe vce(cluster kind)",
    "xtreg y x1 x2, fe vce(cluster g) re",
    "xtreg y x1 x2, fe vce(cluster g) level(90)",
    "xtreg y x1 x2 [aweight = x2], fe vce(cluster g)",
    "xtreg y x1 x2, be vce(cluster g)",
    "xtreg y L.x1, fe vce(cluster g)",
    "xtreg y i.t#i.kind, fe vce(cluster g)",
    "xtreg y i.t#i.t, fe vce(cluster g)",
])
def test_unwitnessed_forms_are_refused(line):
    it, out = interpreter(fe_panel())
    with pytest.raises(Unsupported):
        it.exec_line(line)
    assert "Fixed-effects" not in out.getvalue()


def test_refuses_to_print_what_no_log_shows():
    # an unbalanced panel: sigma_u, the between R-squared and the group-size lines are not pinned
    it, out = interpreter(fe_panel(drop=(3, 17, 40)))
    with pytest.raises(Unsupported):
        it.exec_line("xtreg y x1 x2, fe vce(cluster g)")
    assert "Fixed-effects" not in out.getvalue()
    it.exec_line("quietly xtreg y x1 x2, fe vce(cluster g)")       # quiet: stored, sigma_u missing
    assert it.e["sigma_u"] >= SYSMISS and it.e["N"] == 237
    # a coefficient with no sampling variance: the outcome is fitted exactly, so its digits are rounding noise
    data = fe_panel()
    g = data["g"]
    x1w = data["x1"] - np.array([data["x1"][g == i].mean() for i in g])
    data["y"] = np.array([np.sin(i) for i in g]) + 0.5 * x1w
    it, out = interpreter(data)
    with pytest.raises(Unsupported):
        it.exec_line("xtreg y x1, fe vce(cluster g)")
    assert "Fixed-effects" not in out.getvalue()


def test_cell_terms_pinned_shape_and_label_alignment():
    data = fe_panel(n=60, periods=12)
    data["p"] = data["t"] * 10 - 5                       # 5, 15, ..., 115: levels of one, two and three digits
    it, out = interpreter(data)
    it.exec_line("xtreg y x1 i.kind#i.p i.p, fe vce(cluster g)")
    text = out.getvalue()
    heading = next(i for i, ln in enumerate(text.split("\n")) if ln.lstrip().startswith("kind#p |"))
    rows = text.split("\n")[heading + 1:heading + 40]
    # every level of p (it has a main effect later in the varlist), every level of kind but the lowest
    assert "      2   5  |" in rows[0] and "      2  15  |" in rows[1] and "      2 115  |" in rows[11]
    assert "      3   5  |" in rows[12]
    # the lowest level of kind, and the base level of p in the main effect, are not columns
    assert not any(ln.lstrip().startswith("1 ") for ln in rows[:24])
    assert it.e["_colnames"][1] == "2.kind#5.p"
    # the cell shape no log shows is allowed only when nothing is printed, and only when the base-level cells
    # cannot change the span of the regressors (here the full period dummies of q are in the model)
    data["q"] = data["p"]
    it, _ = interpreter(data)
    it.exec_line("quietly xtreg y x1 i.kind#i.p i.q, fe vce(cluster g)")
    quiet_b = it.e["_b"][0]
    it2, _ = interpreter(data)
    it2.exec_line("quietly xtreg y x1 i.kind##i.p i.q, fe vce(cluster g)")
    assert quiet_b == pytest.approx(it2.e["_b"][0], rel=1e-9)
    assert np.sqrt(it.e["V"][0, 0]) == pytest.approx(np.sqrt(it2.e["V"][0, 0]), rel=1e-9)
    with pytest.raises(Unsupported):
        it.exec_line("xtreg y x1 i.kind#i.p i.q, fe vce(cluster g)")
    with pytest.raises(Unsupported):
        it.exec_line("quietly xtreg y x1 i.kind#i.p, fe vce(cluster g)")      # base cells would change the span


def test_repeat_of_a_term_changes_nothing_but_the_omitted_row():
    data = fe_panel()
    it, _ = interpreter(data)
    it.exec_line("quietly xtreg y x1 x2 i.t, fe vce(cluster g)")
    plain = it.e["_b"].copy(), it.e["V"].copy()
    it.exec_line("quietly xtreg y x1 x2 x2 i.t i.t, fe vce(cluster g)")
    keep = [j for j, name in enumerate(it.e["_colnames"]) if it.e["_b"][j] != 0 or name == "_cons"]
    assert np.allclose(it.e["_b"][keep], plain[0], rtol=1e-12)
    assert np.allclose(it.e["V"][np.ix_(keep, keep)], plain[1], rtol=1e-10, atol=1e-16)


# ---- the panel setting restored from a data file's characteristics ---------------------------------------------

def dataset_with_chars(**chars):
    ds = Dataset([Variable("idd", "double", np.repeat(np.arange(1, 4), 2).astype(float)),
                  Variable("year", "double", np.tile([1.0, 2.0], 3)),
                  Variable("name", "str5", np.array(["a"] * 6, dtype=object)),
                  Variable("y", "double", np.arange(6, dtype=float))])
    ds.chars = {"_dta": dict(chars)}
    return ds


FULL = {"_TSpanel": "idd", "_TStvar": "year", "_TSdelta": "+1.0000000000000X+000", "iis": "idd", "tis": "year"}


def test_restore_panel_and_time_from_characteristics():
    ds = dataset_with_chars(**FULL)
    restore_declaration(ds)
    d = ds.time_declaration
    assert d.panel.name == "idd" and d.time.name == "year" and d.delta == 1
    ds = dataset_with_chars(**dict(FULL, _TSdelta="+1.0000000000000X+003"))      # 8
    restore_declaration(ds)
    assert ds.time_declaration.delta == 8


def test_restore_keeps_the_panel_when_the_stored_time_variable_is_gone():
    # H0TT9U: the file names a time variable it no longer holds; xtreg runs on the panel
    ds = dataset_with_chars(**dict(FULL, _TStvar="gone", tis="gone"))
    restore_declaration(ds)
    d = ds.time_declaration
    assert d.panel.name == "idd" and d.time is None


@pytest.mark.parametrize("chars", [
    {},                                                                        # never declared
    dict(FULL, _TSpanel="missing", iis="missing"),                             # panel variable not in the file
    dict(FULL, iis="year"),                                                    # characteristics disagree
    dict(FULL, tis="idd"),
    dict(FULL, _TSpanel="name", iis="name"),                                   # string panel variable
    dict(FULL, _TStvar="name", tis="name"),                                    # string time variable
    dict(FULL, _TSdelta="+1.1000000000000X+000"),                              # delta 1.5
    dict(FULL, _TSdelta="garbage"),
    dict(FULL, _TSdelta="-1.0000000000000X+000"),
])
def test_restore_refuses_anything_it_cannot_vouch_for(chars):
    ds = dataset_with_chars(**chars)
    restore_declaration(ds)
    assert ds.time_declaration is None


def test_use_restores_the_setting_and_xtreg_works_without_xtset(tmp_path):
    data = fe_panel()
    it, _ = interpreter(data)
    it.ds.chars = {"_dta": {"_TSpanel": "g", "_TStvar": "t", "_TSdelta": "+1.0000000000000X+000", "iis": "g", "tis": "t"}}
    path = tmp_path / "panel.dta"
    it.exec_line(f'save "{path}", replace')
    out = io.StringIO()
    it2 = Interp(out=out)
    it2.exec_line(f'use "{path}", clear')
    assert out.getvalue() == ""                                  # `use` prints nothing about the setting
    assert it2.ds.time_declaration.panel.name == "g"
    it2.exec_line("xtreg y x1 x2, fe vce(cluster g)")
    assert "Group variable: g" in out.getvalue()
    # a file without the characteristics stays undeclared
    it3, _ = interpreter(data, setup=None)
    it3.exec_line(f'save "{tmp_path / "plain.dta"}", replace')
    it4 = Interp(out=io.StringIO())
    it4.exec_line(f'use "{tmp_path / "plain.dta"}", clear')
    assert it4.ds.time_declaration is None
    with pytest.raises(Unsupported):
        it4.exec_line("xtreg y x1, fe vce(cluster g)")


# ---- margins, dydx() post after a linear fit ----------------------------------------------------------------------

def test_margins_after_xtreg_fe_posts_the_coefficient_and_its_variance():
    data = fe_panel()
    it, out = interpreter(data)
    it.exec_line("quietly xtreg y x1 x2 i.t, fe vce(cluster g)")
    fit = it.e
    it.exec_line("quietly margins, dydx(x1) post")
    assert out.getvalue() == ""
    e = it.e
    assert e["cmd"] == "margins" and e["_colnames"] == ["x1"] and e["N"] == 240
    assert e["_b"].shape == (1,) and e["_b"][0] == fit["_b"][0]
    assert e["V"].shape == (1, 1) and e["V"][0, 0] == fit["V"][0, 0]
    it.exec_line("quietly xtreg y x1 x2 i.t, fe vce(cluster g)")
    it.exec_line("quietly margins, dydx(x2 x1) post")
    assert e is not it.e and it.e["_colnames"] == ["x2", "x1"]
    assert it.e["V"][0, 1] == fit["V"][1, 0] and it.e["V"][1, 1] == fit["V"][0, 0]


def test_margins_after_regress_posts_the_coefficient_and_its_variance():
    data = fe_panel()
    for tail in ("", ", robust", ", vce(cluster g)"):
        it, _ = interpreter(data)
        it.exec_line(f"quietly regress y x1 x2{tail}")
        fit = it.e
        it.exec_line("quietly eststo m1: margins, dydx(x2) post")
        assert it.e["_b"][0] == fit["_b"][1] and it.e["V"][0, 0] == fit["V"][1, 1] and it.e["N"] == 240
        assert it.estimates["m1"]["_colnames"] == ["x2"]


def test_margins_name_is_looked_up_among_the_model_variables_first():
    # H0TT9U holds a variable `zeta` outside every model; `dydx(zeta)` reports the fitted `zetavar`
    data = fe_panel()
    data["zetavar"] = data.pop("x2")
    data["zeta"] = np.zeros(len(data["y"]))
    it, _ = interpreter(data)
    it.exec_line("quietly xtreg y x1 zetavar, fe vce(cluster g)")
    it.exec_line("quietly margins, dydx(zeta) post")
    assert it.e["_colnames"] == ["zetavar"]
    it.exec_line("quietly xtreg y x1 zetavar, fe vce(cluster g)")
    it.exec_line("quietly margins, dydx(zetavar) post")
    assert it.e["_colnames"] == ["zetavar"]
    # `x` names two variables of the model: no single reading
    it, _ = interpreter(fe_panel())
    it.exec_line("quietly xtreg y x1 x2, fe vce(cluster g)")
    with pytest.raises(Unsupported):
        it.exec_line("quietly margins, dydx(x) post")


@pytest.mark.parametrize("fit, line", [
    ("regress y x1 x2", "margins, dydx(x1) post"),                        # prints a table no log shows
    ("quietly regress y x1 x2", "quietly margins, dydx(x1)"),             # no post
    ("quietly regress y x1 x2", "quietly margins, dydx(x1) atmeans post"),
    ("quietly regress y x1 c.x1#c.x2", "quietly margins, dydx(x1) post"),
    ("quietly regress y x1 i.kind", "quietly margins, dydx(i.kind) post"),
    ("quietly regress y x1 i.kind", "quietly margins, dydx(kind) post"),
    ("quietly regress y x1 x2", "quietly margins, dydx(inv) post"),       # not a regressor
    ("quietly regress y x1 x2", "quietly margins, dydx(x1 x1) post"),
    ("quietly regress y x1 x2 [aweight = x2], vce(cluster g)", "quietly margins, dydx(x1) post"),
    ("quietly xtreg y x1 x2 x1, fe vce(cluster g)", "quietly margins, dydx(x1) post"),   # the first x1 stays
    ("quietly xtreg y x1 x2 inv, fe vce(cluster g)", "quietly margins, dydx(inv) post"),  # omitted regressor
    ("xtreg y x1 x2, fe vce(cluster g)", "margins, dydx(x1) post"),
])
def test_margins_linear_refusals(fit, line):
    it, _ = interpreter(fe_panel())
    if "aweight" in fit:
        with pytest.raises(Unsupported):
            it.exec_line(fit)
        return
    if "x1#" in fit:
        with pytest.raises(Unsupported):
            it.exec_line(fit)
        return
    it.exec_line(fit)
    if line.endswith("dydx(x1) post") and "x1 x2 x1" in fit:
        it.exec_line(line)                       # the first x1 is kept: this one is allowed
        assert it.e["_colnames"] == ["x1"]
        return
    with pytest.raises(Unsupported):
        it.exec_line(line)


def test_margins_after_a_linear_fit_stops_when_the_data_changed():
    data = fe_panel()
    it, _ = interpreter(data)
    it.exec_line("quietly xtreg y x1 x2, fe vce(cluster g)")
    it.exec_line("quietly replace x1 = x1 + 1")
    with pytest.raises(Unsupported):
        it.exec_line("quietly margins, dydx(x1) post")
    it, _ = interpreter(data)
    it.exec_line("quietly regress y x1 x2")
    it.exec_line("quietly drop if t == 1")
    with pytest.raises(Unsupported):
        it.exec_line("quietly margins, dydx(x1) post")


def test_margins_after_logit_is_unchanged():
    data = fe_panel()
    data["d"] = (data["y"] > np.median(data["y"])).astype(float)
    it, out = interpreter(data)
    it.exec_line("logit d x1 x2")
    it.exec_line("margins, dydx(x1) post")
    assert "Average marginal effects" in out.getvalue()
    assert it.e["N"] == 240                                  # the logit post carries e(N) too


def test_re_still_refuses_fe_only_forms_and_margins_after_re_stops():
    it, _ = interpreter(fe_panel())
    it.exec_line("quietly xtreg y x1 x2")
    assert it.e["model"] == "re"
    with pytest.raises(Unsupported):
        it.exec_line("quietly margins, dydx(x1) post")
    with pytest.raises(StataError):
        it.exec_line("xtreg y nonexistent, fe vce(cluster g)")


def test_quiet_fit_values_that_are_not_pinned_refuse_when_read():
    # Lead review: a quiet fit stores what the printed form refuses; reading those entries must refuse too.
    data = fe_panel(n=60, periods=12)
    data["p"] = data["t"] * 10 - 5
    data["q"] = data["p"]
    it, out = interpreter(data)
    it.exec_line("quietly xtreg y x1 i.kind#i.p i.q, fe vce(cluster g)")   # cell shape no log shows
    cell = next(name for name in it.e["_colnames"] if "#" in name)
    it.exec_line("display _b[x1]")
    assert out.getvalue().strip() != ""
    with pytest.raises(Unsupported):
        it.coef_value("_b", cell)                                         # `display _b[a#b]` does not parse yet
    for line in ("display _b[_cons]", "display _se[_cons]", "matrix b = e(b)",
                 "matrix V = e(V)"):
        with pytest.raises(Unsupported):
            it.exec_line(line)
    it.exec_line("quietly margins, dydx(x1) post")                       # the regressor itself is pinned
    assert it.e["cmd"] == "margins" and it.e["_colnames"] == ["x1"]
    # an exactly fitted regressor: its digits are rounding noise
    data = fe_panel()
    g = data["g"]
    x1w = data["x1"] - np.array([data["x1"][g == i].mean() for i in g])
    data["y"] = np.array([np.sin(i) for i in g]) + 0.5 * x1w
    it, _ = interpreter(data)
    it.exec_line("quietly xtreg y x1, fe vce(cluster g)")
    assert "x1" in it.e["_unpinned"]
    for line in ("display _b[x1]", "quietly margins, dydx(x1) post"):
        with pytest.raises(Unsupported):
            it.exec_line(line)
    # Lead review: panel summaries a fit does not compute refuse on read instead of reading as missing
    it, out = interpreter(fe_panel())
    it.exec_line("quietly xtreg y x1 x2, fe")
    for key in ("sigma_u", "rho", "r2_b", "corr"):
        with pytest.raises(Unsupported):
            it.exec_line(f"display e({key})")
    it.exec_line("display e(sigma_e)")
    assert out.getvalue().strip() not in ("", ".")
    # a stable rank keeps e(df_m) readable
    it, out = interpreter(fe_panel(n=5, periods=8))
    it.exec_line("quietly xtreg y x1 x2 i.t, fe vce(cluster g)")
    it.exec_line("display e(df_m)")
    assert out.getvalue().strip() == "4"


@pytest.mark.parametrize("fit_df, refuses", [(4.0, True), (1000.0, False), (None, False)])
def test_esttab_star_after_a_linear_margins_post_refuses_when_releases_disagree(fit_df, refuses):
    # b/se = 2: normal p = .046 (one star at .05), t(4) p = .12 (none), t(1000) p = .046.
    it, out = interpreter(fe_panel(), setup=None)
    it.estimates["m1"] = {"cmd": "margins", "_b": np.array([0.2]), "V": np.array([[0.01]]), "_colnames": ["x1"],
                          "N": 100.0, "_fit_df_r": fit_df}
    if refuses:
        with pytest.raises(Unsupported):
            it.exec_line("esttab m1, se")
    else:
        it.exec_line("esttab m1, se")
        assert "0.200*" in out.getvalue()
