import io
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "engine"))

from ose import commands  # noqa: E402,F401
from ose.commands.psmatch2 import match_weights  # noqa: E402
from ose.dataset import Dataset, Variable  # noqa: E402
from ose.errors import Unsupported  # noqa: E402
from ose.interp import Interp  # noqa: E402
from ose.missing import SYSMISS  # noqa: E402


def test_radius_reuses_controls():
    scores = np.array([.40, .54, .59, .80, .55, .56, .57, .79, .90])
    weights, support = match_weights(scores, np.arange(9) >= 4, "radius", .05)
    np.testing.assert_allclose(weights, [0, 1.5, 1.5, 1, 1, 1, 1, 1, 0])
    np.testing.assert_array_equal(support, [True] * 8 + [False])


@pytest.mark.parametrize("neighbors, expected", [
    (1, [0, 1, 1, 0, 1, 1, 0, 0]),
    (2, [0, 1, 1, 0, 1, 1, 0, 0]),  # each treated splits .5/.5 over .50 and .525
])
def test_nearest_with_replacement(neighbors, expected):
    # .30 and .915 are off common support; .51 and .53 reuse the controls near .52.
    scores = np.array([.48, .50, .525, .90, .51, .53, .30, .915])
    weights, support = match_weights(scores, np.arange(8) >= 4, "nearest", .05, neighbors)
    np.testing.assert_allclose(weights, expected)
    np.testing.assert_array_equal(support, [True] * 6 + [False] * 2)


@pytest.mark.parametrize("neighbors, scores", [
    (1, [.40, .50, .90, .70]),        # the nearest control is .20 away
    (2, [.20, .55, .90, .56]),        # only one control inside the caliper
])
def test_nearest_refuses_when_the_caliper_binds(neighbors, scores):
    # What the original records for a treated observation whose neighbour is
    # outside the caliper is not witnessed, so the engine refuses.
    with pytest.raises(Unsupported, match="caliper binds"):
        match_weights(np.array(scores), np.arange(4) >= 3, "nearest", .05, neighbors)


@pytest.mark.parametrize("neighbors", [1, 2])
def test_equal_distance_matches_or_refuses(neighbors):
    scores = np.array([.40, .50, .50, .90, .51, .30, .95])
    if neighbors == 2:
        with pytest.raises(Unsupported, match="equidistant"):
            match_weights(scores, np.arange(7) >= 4, "nearest", .05, neighbors)
    else:
        weights, _ = match_weights(scores, np.arange(7) >= 4, "nearest", .05, neighbors)
        np.testing.assert_allclose(weights, [0, .5, .5, 0, 1, 0, 0])


def test_kernel_normalizes_per_treated_observation():
    scores = np.array([.40, .50, .55, .90, .52, .565, .70, .30, .95])
    weights, support = match_weights(scores, np.arange(9) >= 4, "kernel", .06)
    np.testing.assert_allclose(weights, [0, 32 / 59, 27 / 59 + 1, 0, 1, 1, 0, 0, 0])
    np.testing.assert_array_equal(support, [True] * 6 + [False] * 3)


def data():
    x = np.linspace(-.3, .3, 13)
    treatment = [0, 1, 0, 0, 1, 0, 1, 0, 1, 1, 0, 0, 1]
    return Dataset([
        Variable("treated", "byte", np.array(treatment, dtype=float)),
        Variable("x", "float", x.astype(np.float32).astype(float)),
        Variable("complement", "float", (1 - x).astype(np.float32).astype(float)),
    ])


@pytest.mark.parametrize("opts", [
    "common radius ties logit noreplacement caliper(0.05)",
    "common ties logit caliper(0.05)",
    "common ties logit n(2) caliper(0.5)",
    "common kernel logit",
])
def test_dispatch_creates_matching_columns_and_prints_logit(opts):
    out = io.StringIO()
    interp = Interp(out=out)
    interp.ds = data()
    interp.ds.var("x").data[-2] = SYSMISS
    interp.exec_line(f"psmatch2 treated x complement, {opts}")
    ds = interp.ds
    assert ds.var("_pscore").type == "double"
    assert ds.var("_weight").type == "double"
    assert ds.var("_weight").data[-1] == SYSMISS
    assert ds.var("_support").data[-1] == 0
    for var in ("_pscore", "_weight", "_treated", "_support"):
        assert ds.var(var).data[-2] == SYSMISS
    wt = ds.var("_weight").data
    valid = wt < SYSMISS
    treated = ds.var("_treated").data == 1
    np.testing.assert_allclose(wt[valid & ~treated].sum(), wt[valid & treated].sum())
    assert "Logistic regression" in out.getvalue()
    assert "note: complement omitted" in out.getvalue()
    assert "Iteration 0" not in out.getvalue()


@pytest.mark.parametrize("option", [
    "llr", "ate", "outcome(y)", "mahalanobis(x)", "bwidth(.05)", "kerneltype(uniform)", "n(3)",
    "noreplacement", "pscore(score)", "probit", "caliper(1.5)", "caliper(x)", "common()", "radius",
])
def test_unsupported_options_fail_before_changing_data(option):
    interp = Interp(out=io.StringIO())
    interp.ds = data()
    with pytest.raises(Unsupported, match="psmatch2"):
        interp.exec_line("psmatch2 treated x, common ties logit caliper(0.05) " + option)
    assert interp.ds.names() == ["treated", "x", "complement"]
    assert not interp.e


def test_outputs_we_do_not_build_refuse_on_read():
    interp = Interp(out=io.StringIO())
    interp.ds = data()
    interp.exec_line("psmatch2 treated x, common ties logit caliper(0.5)")
    for line in ("summarize _n1", "generate z = _pdif", "describe", "summarize", "keep _all",
                 "generate _id = 1", "save scratch_never_written"):
        with pytest.raises(Unsupported):
            interp.exec_line(line)
    with pytest.raises(Unsupported, match="row order"):
        interp.ds.require_row_order("a command")
    interp.exec_line("keep treated _weight")
    assert interp.ds.names() == ["treated", "_weight"]
