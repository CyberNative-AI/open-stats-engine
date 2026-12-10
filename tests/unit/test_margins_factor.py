"""margins, dydx() over a factor regressor, with atmeans, after logit with oim, robust or cluster covariance.

The reference below is a scalar calculation that shares no code with the command: it builds each profile row by row,
sets the factor to a level by hand and takes the gradient of the mean probability one coefficient at a time.
"""

import io
import math
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine"))

from ose import commands  # noqa: E402,F401
from ose.commands import margins as margins_module  # noqa: E402
from ose.dataset import Dataset, Variable  # noqa: E402
from ose.errors import Unsupported  # noqa: E402
from ose.interp import Interp  # noqa: E402

FACTOR_NOTE = "Note: dy/dx for factor levels is the discrete change from the base level."
FIT = "logit pass i.arm hours dose i.site if keep == 1"


def make(fit=FIT, seed=47):
    rng = np.random.default_rng(seed)
    n = 700
    hours = rng.normal(30, 9, n)
    dose = rng.normal(0, 1, n)
    arm = rng.integers(0, 2, n).astype(float)
    site = rng.integers(1, 5, n).astype(float)
    cluster = rng.integers(1, 41, n).astype(float)
    keep = (rng.random(n) < .8).astype(float)
    eta = -.3 + .03 * (hours - 30) + .25 * dose + .5 * arm - .4 * (site == 2) + .3 * (site == 4)
    passed = (rng.random(n) < 1 / (1 + np.exp(-eta))).astype(float)
    out = io.StringIO()
    it = Interp(out=out)
    it.set_width(99)
    names = ("pass", "arm", "hours", "dose", "site", "cluster", "keep")
    it.ds = Dataset([Variable(name, "double", data.copy())
                     for name, data in zip(names, (passed, arm, hours, dose, site, cluster, keep))])
    it.dispatch(fit)
    out.seek(0)
    out.truncate()
    return it, out, dict(zip(names, (passed, arm, hours, dose, site, cluster, keep)))


def reference(fit, data, name, level_of, atmeans):
    """Mean probability with `name` set to `level_of`, its gradient, from scalar loops over the fitted rows."""
    b, sample = fit["_b"], fit["_sample"].astype(bool)
    rows = np.flatnonzero(sample)
    hours, dose = data["hours"], data["dose"]
    arm, site = data["arm"], data["site"]

    def row(i, arm_i, site_i, hours_i, dose_i):
        return [float(arm_i == 1), hours_i, dose_i, float(site_i == 2), float(site_i == 3), float(site_i == 4), 1.0]

    if atmeans:
        n = len(rows)
        mean_arm1 = math.fsum(arm[rows] == 1) / n
        shares = {k: math.fsum(site[rows] == k) / n for k in (2, 3, 4)}
        base = [mean_arm1, math.fsum(hours[rows]) / n, math.fsum(dose[rows]) / n,
                shares[2], shares[3], shares[4], 1.0]
        prof = [list(base)]
        if name == "arm":
            prof[0][0] = float(level_of == 1)
        elif name == "site":
            for pos, k in zip((3, 4, 5), (2, 3, 4)):
                prof[0][pos] = float(level_of == k)
    else:
        prof = []
        for i in rows:
            r = row(i, arm[i], site[i], hours[i], dose[i])
            if name == "arm":
                r[0] = float(level_of == 1)
            elif name == "site":
                for pos, k in zip((3, 4, 5), (2, 3, 4)):
                    r[pos] = float(level_of == k)
            prof.append(r)
    grad = [0.0] * len(b)
    ps = []
    for r in prof:
        p = 1 / (1 + math.exp(-math.fsum(x * c for x, c in zip(r, b))))
        ps.append(p)
        for j, x in enumerate(r):
            grad[j] += p * (1 - p) * x / len(prof)
    return math.fsum(ps) / len(prof), np.array(grad)


def reference_slope(fit, data, which, atmeans):
    """Derivative of the mean probability with respect to one continuous regressor, by scalar loops."""
    b, rows = fit["_b"], np.flatnonzero(fit["_sample"].astype(bool))
    j = {"hours": 1, "dose": 2}[which]
    n = len(rows)
    cols = [data["arm"][rows] == 1, data["hours"][rows], data["dose"][rows],
            data["site"][rows] == 2, data["site"][rows] == 3, data["site"][rows] == 4, np.ones(n)]
    if atmeans:
        cols = [np.full(1, math.fsum(c) / n) for c in cols]
    m = len(cols[0])
    effect, grad = 0.0, np.zeros(len(b))
    for i in range(m):
        r = [float(c[i]) for c in cols]
        p = 1 / (1 + math.exp(-math.fsum(x * c for x, c in zip(r, b))))
        w = p * (1 - p)
        effect += b[j] * w / m
        for k, x in enumerate(r):
            grad[k] += b[j] * w * (1 - 2 * p) * x / m + (w / m if k == j else 0.0)
    return effect, grad


def table_values(text, label):
    line = next(x for x in text.splitlines() if x.split("|")[0].strip() == label)
    return [float(v) for v in line.split("|")[1].split()]


@pytest.mark.parametrize("vce", ["", ", robust", ", vce(cluster cluster)"])
@pytest.mark.parametrize("atmeans", [False, True])
def test_binary_factor_matches_scalar_reference(vce, atmeans):
    it, out, data = make(FIT + vce)
    fit = it.e
    V = fit["V"]
    it.dispatch("margins, dydx(arm)" + (" atmeans" if atmeans else "") + " post")
    m1, g1 = reference(fit, data, "arm", 1, atmeans)
    m0, g0 = reference(fit, data, "arm", 0, atmeans)
    effect, se = m1 - m0, math.sqrt((g1 - g0) @ V @ (g1 - g0))
    assert it.e["_colnames"] == ["1.arm"]
    assert abs(it.e["_b"][0] - effect) < 1e-12
    assert abs(math.sqrt(it.e["V"][0, 0]) - se) < 1e-12
    shown = table_values(out.getvalue(), "1.arm")
    z = effect / se
    half = norm.ppf(.975) * se
    # Seven significant digits for the estimates and interval; two decimals for z; three for P>|z|.
    for got, want, tol in zip(shown, (effect, se, z, 2 * norm.sf(abs(z)), effect - half, effect + half),
                              (1e-6, 1e-6, .0051, .00051, 1e-6, 1e-6)):
        assert abs(got - want) <= tol


@pytest.mark.parametrize("atmeans", [False, True])
def test_continuous_slopes_match_scalar_reference_with_off_diagonal(atmeans):
    it, out, data = make(FIT + ", robust")
    fit = it.e
    V = fit["V"]
    it.dispatch("margins, dydx(dose hours)" + (" atmeans" if atmeans else "") + " post")
    refs = [reference_slope(fit, data, w, atmeans) for w in ("dose", "hours")]
    effects = np.array([e for e, _ in refs])
    gradient = np.array([g for _, g in refs])
    np.testing.assert_allclose(it.e["_b"], effects, atol=1e-12, rtol=0)
    np.testing.assert_allclose(it.e["V"], gradient @ V @ gradient.T, atol=1e-13, rtol=0)
    assert it.e["_colnames"] == ["dose", "hours"]


def test_layout_conditional_with_every_profile_row_and_note():
    it, out, data = make(FIT + ", robust")
    n = int(it.e["N"])
    it.dispatch("margins, dydx(arm) atmeans")
    lines = out.getvalue().split("\n")
    assert lines[0] == ""
    assert lines[1] == f"{'Conditional marginal effects':<{78 - len(f'Number of obs = {n}')}}Number of obs = {n}"
    assert len(lines[1]) == 78
    assert lines[2] == "Model VCE: Robust"
    assert lines[3] == ""
    assert lines[4] == "Expression: Pr(pass), predict()"
    assert lines[5] == "dy/dx wrt:  1.arm"
    legend = lines[6:14]
    assert legend[0].startswith("At: ") and all(x.startswith("    ") for x in legend[1:])
    assert [x.split("=")[0].split()[-1] for x in legend] == ["0.arm", "1.arm", "hours", "dose",
                                                             "1.site", "2.site", "3.site", "4.site"]
    assert all(x.endswith(" (mean)") for x in legend)
    assert len({x.index("=") for x in legend}) == 1 and len({len(x) for x in legend}) == 1
    assert lines[14] == "" and set(lines[15]) == {"-"}
    assert lines[-3] == "-" * len(lines[-3]) and lines[-2] == FACTOR_NOTE





def test_layout_average_has_no_profile_block_and_oim_label():
    it, out, _ = make()
    it.dispatch("margins, dydx(arm)")
    lines = out.getvalue().split("\n")
    assert lines[1].startswith("Average marginal effects") and lines[2] == "Model VCE: OIM"
    assert lines[5] == "dy/dx wrt:  1.arm" and lines[6] == ""
    assert not any("(mean)" in x for x in lines)
    assert lines[-2] == FACTOR_NOTE


def test_continuous_only_has_no_factor_note_and_small_n_is_not_padded():
    it, out, _ = make()
    it.dispatch("margins, dydx(dose)")
    text = out.getvalue()
    assert "Note: dy/dx" not in text
    n = int(it.e["N"])
    assert f"Number of obs = {n}\n" in text and "=  " not in text.split("\n")[1]


def test_factor_row_wider_than_the_default_stub_widens_the_table():
    it, out, _ = make("logit pass i.arm hours dose if keep == 1")
    it.dispatch("rename arm treatment_arm_group")
    it.dispatch("logit pass i.treatment_arm_group hours dose if keep == 1")
    out.seek(0)
    out.truncate()
    it.dispatch("margins, dydx(treatment_arm_group)")
    lines = out.getvalue().split("\n")
    label = "1.treatment_arm_group"
    rule = next(x for x in lines if x and set(x) == {"-"})
    assert len(rule) == len(label) + 66
    assert any(x.startswith(label + " |") for x in lines)


def test_post_makes_the_effect_available_to_estimates_store():
    it, out, _ = make(FIT + ", robust")
    it.dispatch("margins, dydx(arm) atmeans post")
    it.dispatch("estimates store arm_effect")
    assert it.e["cmd"] == "margins" and it.e["_colnames"] == ["1.arm"]
    assert it.e["V"].shape == (1, 1)
    with pytest.raises(Unsupported):
        it.dispatch("margins, dydx(arm)")


def test_without_post_the_logit_estimates_stay_active():
    it, out, _ = make(FIT + ", robust")
    before = it.e
    it.dispatch("margins, dydx(arm) atmeans")
    assert it.e is before


def test_factor_named_with_the_i_prefix_prints_the_same_block():
    it, out, _ = make()
    it.dispatch("margins, dydx(arm)")
    plain = out.getvalue()
    out.seek(0)
    out.truncate()
    it.dispatch("margins, dydx(i.arm)")
    assert out.getvalue() == plain


@pytest.mark.parametrize("atmeans", [False, True])
def test_multilevel_factor_arithmetic_matches_scalar_reference(atmeans, monkeypatch):
    # Printing a factor with three or more levels is refused (no log shows its layout); the arithmetic is built
    # and checked here by lifting the refusal.
    monkeypatch.setattr(margins_module, "MAX_FACTOR_ROWS", 3)
    it, out, data = make(FIT + ", robust")
    fit = it.e
    V = fit["V"]
    it.dispatch("margins, dydx(site)" + (" atmeans" if atmeans else "") + " post")
    m1, g1 = reference(fit, data, "site", 1, atmeans)
    assert it.e["_colnames"] == ["2.site", "3.site", "4.site"]
    for j, level in enumerate((2, 3, 4)):
        m, g = reference(fit, data, "site", level, atmeans)
        assert abs(it.e["_b"][j] - (m - m1)) < 1e-12
        assert abs(math.sqrt(it.e["V"][j, j]) - math.sqrt((g - g1) @ V @ (g - g1))) < 1e-12


@pytest.mark.parametrize("command", [
    "margins, dydx(site)", "margins, dydx(site) atmeans", "margins, dydx(arm hours)",
    "margins, dydx(arm site)", "margins, dydx(i.hours)", "margins, dydx(c.hours)", "margins, dydx(i.arm#i.site)",
    "margins, dydx(*)", "margins, dydx(_all)", "margins, dydx(arm) atmeans(on)",
    "margins, dydx(arm) at(hours=30)", "margins, dydx(arm) over(site)", "margins, dydx(ib2.site)",
    "margins, dydx(arm arm)", "margins, dydx(1.arm)", "margins, dydx(arm) vce(unconditional)",
    "margins arm, dydx(hours)", "margins, dydx(arm) atmeans post(x)",
])
def test_refused_forms_print_nothing_and_keep_the_fit(command):
    it, out, _ = make(FIT + ", robust")
    before = it.e
    with pytest.raises(Unsupported):
        it.dispatch(command)
    assert not out.getvalue() and it.e is before


def test_atmeans_with_an_interaction_in_the_model_is_refused_but_average_runs():
    it, out, _ = make("logit pass i.arm##i.site hours dose if keep == 1, robust")
    with pytest.raises(Unsupported, match="interactions"):
        it.dispatch("margins, dydx(hours) atmeans")
    it.dispatch("margins, dydx(hours)")
    assert "Average marginal effects" in out.getvalue()


def test_a_factor_entering_an_interaction_is_refused():
    it, out, _ = make("logit pass i.arm##i.site hours dose if keep == 1, robust")
    with pytest.raises(Unsupported, match="additive"):
        it.dispatch("margins, dydx(arm)")


def test_weighted_or_other_estimators_are_refused():
    it, out, _ = make()
    it.e = it.e | {"wtype": "fweight"}
    with pytest.raises(Unsupported, match="weighted"):
        it.dispatch("margins, dydx(arm)")
    it.e = {"cmd": "poisson"}
    with pytest.raises(Unsupported, match="oim, robust or cluster"):
        it.dispatch("margins, dydx(arm)")


def test_factor_level_missing_from_the_fit_is_refused():
    it, out, data = make()
    # The fitted columns hold levels 1..3 of site; a change to the data stops with the regressors-changed refusal.
    it.dispatch("replace site = 9 in 1")
    with pytest.raises(Unsupported, match="regressors changed"):
        it.dispatch("margins, dydx(arm)")


def test_a_binary_variable_entered_plainly_is_still_a_continuous_slope():
    it, out, _ = make("logit pass arm hours dose if keep == 1")
    it.dispatch("margins, dydx(arm)")
    text = out.getvalue()
    assert "dy/dx wrt:  arm" in text and "Note: dy/dx" not in text


def test_a_value_labelled_factor_is_refused():
    it, out, _ = make(FIT + ", robust")
    it.dispatch('label define armlab 0 "Control" 1 "Treated"')
    it.dispatch("label values arm armlab")
    with pytest.raises(Unsupported, match="value-labelled"):
        it.dispatch("margins, dydx(arm) atmeans")
    assert not out.getvalue()


def test_a_wide_row_label_near_the_line_width_is_refused():
    it, out, _ = make("logit pass i.arm hours dose if keep == 1")
    it.dispatch("rename arm treatment_arm_group")
    it.dispatch("logit pass i.treatment_arm_group hours dose if keep == 1")
    it.set_width(79)
    out.seek(0)
    out.truncate()
    with pytest.raises(Unsupported, match="linesize 80"):
        it.dispatch("margins, dydx(treatment_arm_group)")
    assert not out.getvalue()
