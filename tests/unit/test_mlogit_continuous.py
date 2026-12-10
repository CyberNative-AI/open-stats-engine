"""The one-regressor margins command against an independently evaluated invented fit."""
import io
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "engine"))

from ose import fvars  # noqa: E402
from ose.commands import margins
from ose.dataset import Dataset, Variable
from ose.errors import Unsupported
from ose.interp import Interp


@pytest.fixture
def witness():
    return json.loads(Path(__file__).with_name("fixture_mlogit_continuous.json").read_text())


def make(witness, base):
    out = io.StringIO()
    it = Interp(out=out)
    covariate, outcome = witness["covariate"], witness["depvar"]
    x = np.asarray(witness["covariate_values"], dtype=float)
    outcomes = np.asarray(witness["outcomes_in_display_order"])
    it.ds = Dataset([Variable(covariate, "double", x),
                     Variable(outcome, "double", np.resize(outcomes.astype(float), len(x)))])
    sample = np.asarray(witness["estimation_sample_mask"])
    terms = fvars.parse(it.ds, covariate)
    cols = fvars.design(it.ds, terms, np.flatnonzero(sample))
    original_free = np.asarray(witness["nonbase_outcomes_in_vce_order"])
    free = outcomes[outcomes != base]
    coefficient = np.asarray(witness["coefficients_by_outcome"])
    # Subtract the new base's equation and apply the same reparameterization to the VCE.
    equation = (outcomes[:, None] == original_free).astype(float)
    base_index = np.searchsorted(outcomes, base)
    free_indices = np.searchsorted(outcomes, free)
    transform = np.kron(equation[free_indices] - equation[base_index], np.eye(2))
    covariance = transform @ np.asarray(witness["vce_outcome_major"]) @ transform.T
    it.e = {
        "cmd": "mlogit", "depvar": outcome, "vcetype": "Robust",
        "_sample": sample, "_sample_ds": it.ds, "_sample_epoch": it.ds.row_epoch, "_cols": cols,
        "_mlogit": {
            "B": (coefficient[free_indices] - coefficient[base_index]).T,
            "V": covariance, "outcomes": outcomes, "base": base, "others": free,
        },
    }
    return it, out


@pytest.mark.parametrize("base", [1, 3])
def test_continuous_inference_layout_and_post(witness, base, monkeypatch):
    it, out = make(witness, base)
    actual = []
    format_row = margins.coef_line

    def record(label, indent, *row, **kwargs):
        actual.append(row)
        return format_row(label, indent, *row, **kwargs)

    monkeypatch.setattr(margins, "coef_line", record)
    before = it.e
    command = f"margins, dydx({witness['covariate']}) atmeans"
    it.dispatch(command)
    assert it.e is before
    covariate = witness["covariate"]
    values = np.asarray(witness["covariate_values"], dtype=float)
    profile = values[np.asarray(witness["estimation_sample_mask"], dtype=bool)].mean()
    assert f"At: {covariate} = {profile:.6f} (mean)" in out.getvalue()
    assert "Number of obs = 7" in out.getvalue()
    assert "Model VCE: Robust" in out.getvalue()
    assert f"{covariate:<12} |\n    _predict |" in out.getvalue()
    assert "(base outcome)" not in out.getvalue()
    assert all(f"{v}._predict: Pr(choice=={v})" in out.getvalue()
               for v in witness["outcomes_in_display_order"])
    actual.clear()
    it.dispatch(command + " post")
    expected = np.asarray(witness["expected_inference_by_outcome"])
    tolerance = witness["tolerances"]["mean_inference_covariance_absolute"]
    z_tolerance = witness["tolerances"]["z_absolute"]
    assert np.all(np.abs(np.asarray(actual) - expected) <= [tolerance, tolerance, z_tolerance,
                                                           tolerance, tolerance, tolerance])
    assert it.e["cmd"] == "margins" and it.e["N"] == witness["expected_sample_N"]
    posted = it.e["_mlogit_margins"]
    np.testing.assert_allclose(posted["b"], expected[:, 0], atol=tolerance, rtol=0)
    np.testing.assert_allclose(posted["V"], witness["expected_delta_covariance"], atol=tolerance, rtol=0)
    assert abs(posted["b"].sum()) <= tolerance
    np.testing.assert_allclose(posted["V"].sum(axis=0), 0, atol=tolerance, rtol=0)
    with pytest.raises(Unsupported, match="no coefficient vector"):
        it.dispatch("display _b[temperature]")


@pytest.mark.parametrize("options", [
    "dydx(temperature)",
    "dydx(temperature choice) atmeans",
    "dydx(i.temperature) atmeans",
    "dydx(temperature) atmeans at(temperature=3)",
    "dydx(temperature) atmeans over(choice)",
    "dydx(temperature) atmeans predict(pr)",
    "dydx(temperature) atmeans vce(unconditional)",
])
def test_unsupported_continuous_requests_leave_fit_and_output_intact(witness, options):
    it, out = make(witness, witness["base_outcome"])
    before = it.e
    with pytest.raises(Unsupported):
        it.dispatch("margins, " + options)
    assert it.e is before and out.getvalue() == ""


def test_continuous_refuses_an_outcome_label_attached_after_fit(witness):
    it, out = make(witness, witness["base_outcome"])
    it.dispatch("label define picks 1 First")
    it.dispatch("label values choice picks")
    before = it.e
    with pytest.raises(Unsupported, match="value-labelled outcome"):
        it.dispatch("margins, dydx(temperature) atmeans")
    assert it.e is before and out.getvalue() == ""


def test_continuous_refuses_a_name_longer_than_the_name_field(witness):
    # Widened column or abbreviated name: no log shows which, so the command refuses before printing.
    witness = dict(witness, covariate="temperature_ab")
    it, out = make(witness, witness["base_outcome"])
    before = it.e
    with pytest.raises(Unsupported, match="longer than 12"):
        it.dispatch("margins, dydx(temperature_ab) atmeans")
    assert it.e is before and out.getvalue() == ""
