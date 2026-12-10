"""Invented controls for conditional likelihood and the quiet panel command."""
import math
from itertools import combinations

import numpy as np
import pytest

from test_eststo import mk
from ose.commands.conditional_logit import _stratum_moments, fit_conditional_logit
from ose.dataset import Dataset, Variable
from ose.errors import StataError, Unsupported
from ose.missing import SYSMISS


def fixture():
    group = np.repeat([1., 2., 3.], 2)
    x = np.tile([0., 1.], 3)
    y = np.array([0., 1., 0., 1., 1., 0.])
    return group, x, y


def test_six_rows_distinguish_conditional_and_pooled_logit():
    group, x, y = fixture()
    it, _ = mk()
    it.ds = Dataset([Variable(name, "double", values)
                     for name, values in (("group", group), ("x", x), ("y", y))])
    it.dispatch("quietly xtset group")
    it.dispatch('eststo paired, title("Conditional"): quietly xtlogit y x, fe')
    fit = it.estimates["paired"]
    assert fit["_colnames"] == ["x"]
    assert "df_r" not in fit
    assert (fit["N"], fit["N_g"], fit["rank"]) == (6, 3, 1)
    assert (fit["_b"][0], math.sqrt(fit["V"][0, 0]), fit["ll"]) == pytest.approx(
        (math.log(2), math.sqrt(3 / 2), math.log(4 / 27)), abs=1e-9)
    it.dispatch("quietly logit y x")
    assert it.e["_b"][0] == pytest.approx(math.log(4), abs=1e-8)
    shifted = x + np.repeat([4., -3., 2.], 2)
    b, covariance, ll, _, _ = fit_conditional_logit(shifted[::-1, None], y[::-1], group[::-1])
    np.testing.assert_allclose(b, fit["_b"], atol=1e-12)
    np.testing.assert_allclose(covariance, fit["V"], atol=1e-12)
    assert ll == pytest.approx(fit["ll"], abs=1e-12)


def test_multi_event_recursion_against_subset_enumeration():
    x = np.array([[1., 3.], [1., 0.], [2., 1.], [-1., 0.], [1., -1.]])
    y = np.array([False, True, True, False, False])
    beta = np.array([0.2, -0.7])
    differences = np.array([x[list(pair)].sum(axis=0) - x[y].sum(axis=0)
                            for pair in combinations(range(len(y)), 2)])
    weights = np.exp(differences @ beta)
    probabilities = weights / weights.sum()
    mean = probabilities @ differences
    centered = differences - mean
    mass, score, information = _stratum_moments(beta, x, y, 2)
    assert mass == pytest.approx(math.log(weights.sum()), abs=1e-13)
    np.testing.assert_allclose(score, mean, atol=1e-13)
    np.testing.assert_allclose(information, (probabilities[:, None] * centered).T @ centered, atol=1e-13)


def test_qualifiers_and_complete_cases_precede_the_group_drop():
    group, x, y = fixture()
    it, out = mk()
    it.ds = Dataset([Variable(name, "double", values) for name, values in (
        ("group", np.r_[0., 0., 0., group, 4., 4., 4., 5., 5., 5., SYSMISS]),
        ("x", np.r_[3., 0., 1., x, 0., 1., SYSMISS, 0., 1., 3., 1.]),
        ("y", np.r_[1., 0., 0., y, 0., 0., 1., 1., 1., 0., 0.]),
        ("selected", np.r_[np.ones(14), 0., 1.]),
    )])
    it.dispatch("quietly xtset group")
    it.dispatch("quietly xtlogit y x if selected == 1 in 2/16, fe")
    np.testing.assert_array_equal(np.flatnonzero(it.e["_sample"]), np.arange(3, 9))
    assert it.e["N_g"] == 3
    assert out.getvalue() == ""


@pytest.mark.parametrize("fit_command", [
    "xtlogit y x, fe",
    "quietly xtlogit y i.x, fe",
    "quietly xtlogit y x [fw=x], fe",
    "quietly xtlogit y x, fe vce(robust)",
    "quietly clogit y x, group(group)",
])
def test_unwitnessed_forms_refuse_without_replacing_the_fit(fit_command):
    group, x, y = fixture()
    it, out = mk()
    it.ds = Dataset([Variable(name, "double", values)
                     for name, values in (("group", group), ("x", x), ("y", y))])
    it.dispatch("quietly xtset group")
    it.dispatch("quietly xtlogit y x, fe")
    fit = it.e
    with pytest.raises(Unsupported):
        it.dispatch(fit_command)
    assert it.e is fit and out.getvalue() == ""


def test_separation_does_not_pass_on_likelihood_tolerance_alone():
    group, x, _ = fixture()
    with pytest.raises(Unsupported, match="finite solution"):
        fit_conditional_logit(x[:, None], x, group)


def test_outcome_variation_is_judged_after_the_if_filter_and_complete_cases():
    # Invented eight-panel sample. Panel G varies only through
    # a row the `if` drops; panel H only through a row whose regressor is missing.
    # Judging variation before the filter, before complete cases or before both
    # would keep 10, 9 or 14 rows; dropping all-0 or all-1 panels alone keeps 8 or 18.
    panels = ([(1, 0, 0., 1)] + [(2, 0, 0., 0)] + [(3, 0, 0., 0)] * 3 + [(4, 0, 0., 1)] * 2
              + [(5, 0, 0., 0), (5, 0, 1., 1)] + [(6, 0, 1., 0), (6, 0, 0., 1), (6, 0, 0., 0)]
              + [(7, 0, 0., 0)] * 5 + [(7, 1, 1., 1)]
              + [(8, 0, 0., 0)] * 4 + [(8, 0, SYSMISS, 1)])
    group, flagged, x, y = (np.array(column, dtype=float) for column in zip(*panels))
    it, out = mk()
    it.ds = Dataset([Variable(name, "double", values) for name, values in (
        ("group", group), ("flagged", flagged), ("x", x), ("y", y))])
    it.dispatch("quietly xtset group")
    it.dispatch("quietly xtlogit y x if flagged != 1, fe")
    assert (it.e["N"], it.e["N_g"]) == (5, 2)
    np.testing.assert_array_equal(np.flatnonzero(it.e["_sample"]), np.arange(7, 12))
    assert out.getvalue() == ""


@pytest.mark.parametrize("rest", [
    "y x, group(group) or",
    "y x, group(group) vce(robust)",
    "y x, strata(group)",
    "y x [fw=x], group(group)",
    "y x, group(group) offset(x)",
    "y x, group(group) group(x)",
    "y x ib2.z, group(group)",
    "y i.x i.z, group(group)",
])
def test_clogit_unwitnessed_syntax_refuses_without_printing(rest):
    it, out = mk()
    it.dispatch("quietly regress y x")
    previous = it.e
    with pytest.raises(Unsupported):
        it.dispatch(f"clogit {rest}")
    assert it.e is previous and out.getvalue() == ""


def test_clogit_refuses_an_unsettled_preliminary_fit_without_partial_output():
    group, x, _ = fixture()
    it, out = mk()
    it.ds = Dataset([Variable(name, "double", values)
                     for name, values in (("group", group), ("x", x), ("y", x))])
    previous = it.e
    with pytest.raises(Unsupported, match="digits not settled"):
        it.dispatch("clogit y x, group(group)")
    assert it.e is previous and out.getvalue() == ""


def test_clogit_refuses_when_every_group_is_dropped_and_keeps_the_empty_sample_error():
    group, x, _ = fixture()
    it, out = mk()
    it.ds = Dataset([Variable(name, "double", values)
                     for name, values in (("group", group), ("x", x), ("y", np.ones(len(x))))])
    previous = it.e
    with pytest.raises(Unsupported, match="every group dropped"):
        it.dispatch("clogit y x, group(group)")
    assert it.e is previous and out.getvalue() == ""
    with pytest.raises(StataError) as exc:
        it.dispatch("clogit y x if x > 1e9, group(group)")
    assert exc.value.rc == 2000 and it.e is previous
