import io
import os
import sys

import numpy as np
import pytest
from scipy.special import ndtri

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "engine"))

from ose import commands  # noqa: E402,F401
from ose.commands.pstest import Sample, _probit  # noqa: E402
from ose.dataset import Dataset, Variable  # noqa: E402
from ose.errors import Unsupported  # noqa: E402
from ose.interp import Interp  # noqa: E402
from ose.missing import SYSMISS  # noqa: E402

WRONG_OPTIONS = "pstest requires plain covariates and the both label options"


def mixed_sample():
    interp = Interp(out=io.StringIO())
    interp.ds = Dataset([
        Variable("x", "double", np.r_[np.tile([-1., 3.], 10), np.tile([-1., 1.], 10)], label="Amount spent per month"),
        Variable("binary", "byte", np.repeat([0., 1., 0., 1.], [5, 15, 10, 10])),
        Variable("_treated", "byte", np.repeat([1., 0.], 20)),
        Variable("_support", "byte", np.ones(40)),
        Variable("_weight", "double", np.ones(40)),
    ])
    return interp


def test_mixed_binary_counts_in_bias_but_not_variance_percentage():
    interp = mixed_sample()
    before = [v.data.copy() for v in interp.ds.vars]
    interp.set_width(99)  # harness --linesize 100 path
    interp.exec_line("pstest x binary, both label")
    rows = interp.transcript.getvalue().splitlines()
    assert next(row for row in rows if row.startswith("Amount")).endswith("4.00*")
    assert next(row for row in rows if row.startswith("binary")).endswith(".")
    expected_bias = np.mean(np.float32([100 / np.sqrt(50 / 19), 25 / np.sqrt(8.75 / 38)]), dtype=float)
    for label in ("Unmatched", "Matched"):
        row = next(row for row in rows if row.startswith(f" {label}"))
        fields = row.split("|")[1].split()
        assert fields[3:5] == [f"{expected_bias:.1f}"] * 2
        assert fields[-1] == "100"
    for var, original in zip(interp.ds.vars, before, strict=True):
        np.testing.assert_array_equal(var.data, original)


def test_weighted_probit_against_saturated_binary_design():
    x = np.repeat([0., 1.], 4)
    treated = np.tile([False, False, True, True], 2)
    weight = np.array([.75, 1.25, 1, 2, 2, 2, 1, 1])
    (pseudo_r2, lr, _), index = _probit(Sample(x[:, None], treated, weight))
    full_ll = 3 * np.log(3 / 5) + 2 * np.log(2 / 5) + 2 * np.log(2 / 6) + 4 * np.log(4 / 6)
    null_ll = 5 * np.log(5 / 11) + 6 * np.log(6 / 11)
    np.testing.assert_allclose(index, np.repeat(ndtri([3 / 5, 2 / 6]), 4), atol=1e-10, rtol=0)
    assert pseudo_r2 == pytest.approx(1 - full_ll / null_ll, abs=1e-10)
    assert lr == pytest.approx(2 * (full_ll - null_ll), abs=1e-10)


def test_separated_probit_refuses_the_table():
    interp = mixed_sample()
    interp.ds.var("x").data[:20] += 10
    with pytest.raises(Unsupported, match="finite optimum"):
        interp.exec_line("pstest x binary, both label")
    assert interp.transcript.getvalue() == ""


@pytest.mark.parametrize("command, message", [
    ("pstest binary, both label", "%Var"),
    ("pstest x binary, both label graph", WRONG_OPTIONS),
    ("pstest x if binary, both label", WRONG_OPTIONS),
    ("pstest x x, both label", "distinct covariates"),
])
def test_unsupported_display_produces_no_partial_output(command, message):
    interp = mixed_sample()
    with pytest.raises(Unsupported, match=message):
        interp.exec_line(command)
    assert interp.transcript.getvalue() == ""


@pytest.mark.parametrize("column, bad, message", [
    ("_treated", SYSMISS, "valid treatment"),
    ("_support", 0, "matching control weight mass"),
    ("_weight", 2, "unit matched treated weights"),
    ("_weight", -1, "valid treatment"),
    ("x", SYSMISS, "complete numeric covariates"),
])
def test_refuses_inconsistent_matching_state(column, bad, message):
    interp = mixed_sample()
    interp.ds.var(column).data[0] = bad
    with pytest.raises(Unsupported, match=message):
        interp.exec_line("pstest x binary, both label")
    assert interp.transcript.getvalue() == ""


def test_results_refuse_on_read_after_the_display():
    interp = mixed_sample()
    interp.exec_line("pstest x binary, both label")
    for read in ("display e(N)", "display r(meanbias)", "display _b[x]"):
        with pytest.raises(Unsupported, match="after pstest"):
            interp.exec_line(read)


@pytest.mark.parametrize("label", ["Amount", "Amount spent per month, in units"])
def test_label_width_the_witness_does_not_settle_refuses(label):
    interp = mixed_sample()
    interp.ds.var("x").label = label
    with pytest.raises(Unsupported, match="label column width"):
        interp.exec_line("pstest x binary, both label")
    assert interp.transcript.getvalue() == ""
