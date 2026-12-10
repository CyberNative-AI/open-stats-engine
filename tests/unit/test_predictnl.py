"""Invented interaction contrasts checked against a scalar delta-method calculation."""
import io
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "engine"))

from ose import commands  # noqa: E402,F401
from ose.dataset import Dataset, Variable  # noqa: E402
from ose.errors import StataError, Unsupported  # noqa: E402
from ose.interp import Interp  # noqa: E402
from ose.missing import EXT, SYSMISS  # noqa: E402


def fitted(covariate="dose", *, options=", robust", missing_x=False):
    rng = np.random.default_rng(193)
    n = 31
    x = rng.uniform(-2, 3, n)
    x[:2] = [-1.25, 2.75]
    active, comparison, nuisance = rng.normal(size=(3, n))
    active_slope = active * x
    comparison_slope = comparison * x
    # Keep the coefficient order different from the order in the contrast.
    terms = {
        comparison_slope_name(covariate): comparison_slope,
        "nuisance": nuisance,
        "active": active,
        covariate: x,
        "comparison": comparison,
        active_slope_name(covariate): active_slope,
    }
    X = np.column_stack([*terms.values(), np.ones(n)])
    y = X @ [1.9, -0.2, 0.7, 1.3, -0.8, -1.1, 0.4] + rng.normal(size=n) * (1 + x**2)
    # Row 1 is excluded by its response, row 2 by an unrelated predictor.
    y[0] = SYSMISS
    nuisance[1] = SYSMISS
    if missing_x:
        # These two rows have missing values in the expression itself.
        x[-2:] = [SYSMISS, EXT["d"]]
    variables = {"outcome": y, **terms}
    it = Interp(out=io.StringIO())
    it.ds = Dataset([Variable(k, "double", v) for k, v in variables.items()])
    it.exec_line(f"regress outcome {' '.join(terms)}{options}")
    it.transcript.seek(0)
    it.transcript.truncate()
    return it, X[2:], y[2:]


def active_slope_name(covariate):
    return f"active_by_{covariate}"


def comparison_slope_name(covariate):
    return f"comparison_by_{covariate}"


def expression(covariate):
    return (f"(_b[active] +_b[{active_slope_name(covariate)}]*{covariate}) - "
            f"(_b[comparison]+ _b[{comparison_slope_name(covariate)}]*{covariate})")


@pytest.mark.parametrize(("covariate", "storage"), [("dose", "float"), ("followup_index", "double")])
def test_predictnl_uses_full_covariance_and_predicts_outside_estimation_sample(covariate, storage):
    it, X, y = fitted(covariate)
    if storage == "double":
        it.exec_line("set type double")
    fit = it.e
    saved_b, saved_v = fit["_b"].copy(), fit["V"].copy()
    it.exec_line(f"predictnl effect = {expression(covariate)}, se(effect_se)")

    # Compute HC1 from the invented data independently of the engine's stored fit.
    coefficients, *_ = np.linalg.lstsq(X, y, rcond=None)
    residuals = y - X @ coefficients
    bread = np.linalg.inv(X.T @ X)
    covariance = sum(np.outer(bread @ row, bread @ row) * residual**2
                     for row, residual in zip(X, residuals)) * len(y) / (len(y) - X.shape[1])
    assert not fit["_sample"][:2].any()
    prediction, se = it.ds.find("effect"), it.ds.find("effect_se")
    assert prediction.type == se.type == storage
    for row, x in enumerate((-1.25, 2.75)):
        weights = (-x, 0, 1, 0, -1, x, 0)
        expected = math.fsum(w * b for w, b in zip(weights, coefficients))
        variance = math.fsum(w * covariance[i, j] * z
                             for i, w in enumerate(weights) for j, z in enumerate(weights))
        diagonal_only = math.fsum(w**2 * covariance[i, i] for i, w in enumerate(weights))
        assert not math.isclose(variance, diagonal_only, rel_tol=1e-4)
        if storage == "float":
            assert prediction.data[row] == float(np.float32(expected))
            assert se.data[row] == float(np.float32(math.sqrt(variance)))
        else:
            assert prediction.data[row] == pytest.approx(expected, abs=1e-12)
            assert se.data[row] == pytest.approx(math.sqrt(variance), abs=1e-12)
    assert it.transcript.getvalue() == ""
    assert it.e is fit
    np.testing.assert_array_equal(it.e["_b"], saved_b)
    np.testing.assert_array_equal(it.e["V"], saved_v)


@pytest.mark.parametrize(("statement", "error"), [
    ("predictnl effect = _b[active]*_b[comparison], se(effect_se)", Unsupported),
    ("predictnl effect = {expr}, se(effect)", StataError),
    ("predictnl effect = {expr}, se(outcome)", StataError),
    ("predictnl effect = {expr}, se(_n)", StataError),
    ("predictnl effect = {expr}, se(effect_se) ci(lo hi)", Unsupported),
    ("predictnl effect = {expr} if dose > 1, se(effect_se)", Unsupported),
    ("predictnl effect = (_b[ac tive] + _b[active_by_dose]*dose) - "
     "(_b[comparison] + _b[comparison_by_dose]*dose), se(effect_se)", Unsupported),
    ("predictnl effect = (_b[absent] + _b[active_by_dose]*dose) - "
     "(_b[comparison] + _b[comparison_by_dose]*dose), se(effect_se)", Unsupported),
])
def test_predictnl_refuses_before_creating_either_output(statement, error):
    it, _, _ = fitted()
    before = it.ds.names()
    fit = it.e
    with pytest.raises(error):
        it.exec_line(statement.format(expr=expression("dose")))
    assert it.ds.names() == before
    assert it.e is fit
    assert it.transcript.getvalue() == ""


@pytest.mark.parametrize("options", ["", " [pw=2], robust"])
def test_predictnl_requires_an_unweighted_robust_fit(options):
    it, _, _ = fitted(options=options)
    before = it.ds.names()
    with pytest.raises(Unsupported, match="unweighted robust regress"):
        it.exec_line(f"predictnl effect = {expression('dose')}, se(effect_se)")
    assert it.ds.names() == before


def test_predictnl_refuses_missing_rows_in_the_expression_variable():
    # No published log shows what predictnl prints for those rows.
    it, _, _ = fitted(missing_x=True)
    before = it.ds.names()
    with pytest.raises(Unsupported, match="missing values"):
        it.exec_line(f"predictnl effect = {expression('dose')}, se(effect_se)")
    assert it.ds.names() == before
    assert it.transcript.getvalue() == ""


def test_predictnl_refuses_a_constant_prediction():
    # The same coefficient on both sides gives zero on every row.
    it, _, _ = fitted()
    before = it.ds.names()
    with pytest.raises(Unsupported, match="constant"):
        it.exec_line("predictnl effect = (_b[active] + _b[active_by_dose]*dose) - "
                     "(_b[active] + _b[active_by_dose]*dose), se(effect_se)")
    assert it.ds.names() == before
    assert it.transcript.getvalue() == ""
