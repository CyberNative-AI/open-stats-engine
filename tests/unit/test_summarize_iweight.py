"""Importance-weight `summarize`: only r(mean), for the form Figure A2 of HNPXO1 uses.

Everything else an importance-weight summary returns has no reference output, so it refuses
on read. The reference below is a plain-Python weighted mean, not the engine's code.
"""
import math

import pytest

from test_core import run
from ose.errors import Unsupported

VALUES = [1.25, -2.5, 8.0, 10.5, 3.0]
WEIGHTS = [2.5, 1.0, 0.25, 3.0, 0.5]

# Rows 1-5 are the sample. Row 6 has a zero weight and an extreme x; row 7 has a missing weight
# but lies outside the `if`; row 8 has a missing x and a missing weight; row 9 has a missing x.
SETUP = """set obs 9
generate double x = .
generate double w = .
generate byte keep = 1
replace x = 1e6 in 6
replace w = 0 in 6
replace x = 7 in 7
replace keep = 0 in 7
replace w = .a in 8
replace w = 4 in 9
"""
for _i, (_x, _w) in enumerate(zip(VALUES, WEIGHTS), start=1):
    SETUP += f"replace x = {_x} in {_i}\nreplace w = {_w} in {_i}\n"


def reference_mean(values, weights):
    return math.fsum(x * w for x, w in zip(values, weights)) / math.fsum(weights)


def mean_of(src, tmp_path):
    it, out = run(src, tmp_path)
    assert "Variable |" not in out and "Obs" not in out
    return it.r["mean"]


def test_unequal_zero_and_excluded_rows_match_the_reference(tmp_path):
    got = mean_of(SETUP + "quietly summarize x [iw = w] if keep == 1\n", tmp_path)
    assert got == pytest.approx(reference_mean(VALUES, WEIGHTS), rel=1e-12)
    # The weights matter: the plain mean of the same rows is far away.
    assert abs(got - sum(VALUES) / len(VALUES)) > 0.5


@pytest.mark.parametrize("spelling", ["iw", "iweight"])
def test_agrees_with_the_admitted_analytic_weight_mean(tmp_path, spelling):
    iw = mean_of(SETUP + f"quietly summarize x [{spelling} = w] if keep == 1\n", tmp_path)
    aw = mean_of(SETUP + "quietly summarize x [aw = w] if keep == 1\n", tmp_path)
    assert iw == pytest.approx(aw, rel=1e-12)


def test_zero_weight_rows_do_not_move_the_mean(tmp_path):
    with_zero = mean_of(SETUP + "quietly summarize x [iw = w] in 1/6\n", tmp_path)
    without = mean_of(SETUP + "quietly summarize x [iw = w] in 1/5\n", tmp_path)
    assert with_zero == pytest.approx(without, rel=1e-15)


def test_scaling_the_weights_leaves_the_mean(tmp_path):
    a = mean_of(SETUP + "quietly summarize x [iw = w] in 1/5\n", tmp_path)
    b = mean_of(SETUP + "quietly summarize x [iw = 40*w] in 1/5\n", tmp_path)
    assert b == pytest.approx(a, rel=1e-12)


def test_missing_values_outside_the_sample_are_not_errors(tmp_path):
    # Row 8 (missing x, missing weight) and row 9 (missing x) drop out because x is missing.
    got = mean_of(SETUP + "quietly summarize x [iw = w] if _n != 7\n", tmp_path)
    assert got == pytest.approx(reference_mean(VALUES, WEIGHTS), rel=1e-12)


def test_identical_values_give_exactly_that_value(tmp_path):
    src = "set obs 3\ngenerate double x = 0.1\ngenerate double w = _n / 3\nquietly summarize x [iw = w]\n"
    assert mean_of(src, tmp_path) == 0.1


def test_figure_a2_shape_support_weights_and_scalar(tmp_path):
    src = SETUP + ("generate byte s = 1\nquietly summarize x [iw = s] if keep == 1 & _n < 6\n"
                   "scalar lo_a = r(mean)\n"
                   "quietly summarize x [iw = w] if keep == 1 & _n < 6\nscalar lo_b = r(mean)\n")
    it, _ = run(src, tmp_path)
    assert it.scalars["lo_a"] == pytest.approx(sum(VALUES) / 5, rel=1e-12)
    assert it.scalars["lo_b"] == pytest.approx(reference_mean(VALUES, WEIGHTS), rel=1e-12)


@pytest.mark.parametrize("name", ["N", "sum_w", "sum", "Var", "sd", "min", "max"])
def test_other_results_refuse_on_read(tmp_path, name):
    base = SETUP + "quietly summarize x [iw = w] if keep == 1\n"
    with pytest.raises(Unsupported, match="not pinned"):
        run(base + f"scalar s = r({name})\n", tmp_path)
    with pytest.raises(Unsupported, match="not pinned"):
        run(base + f"local s = `r({name})'\n", tmp_path)


def test_a_later_summary_restores_every_result(tmp_path):
    it, _ = run(SETUP + "quietly summarize x [iw = w] if keep == 1\nquietly summarize x if keep == 1\n", tmp_path)
    assert it.r["N"] == 6 and "_unpinned" not in it.r


@pytest.mark.parametrize("command", [
    "quietly summarize x [iw = w], detail",            # weighted percentiles unwitnessed
    "summarize x [iw = w]",                            # printed table
    "summarize x [iw = w], meanonly",                  # unwitnessed option
    "quietly summarize x [iw = w], meanonly",          # same option under quietly
    "quietly summarize x w [iw = w]",                  # more than one variable
    "quietly summarize [iw = w]",                      # all variables
    "quietly bysort keep: summarize x [iw = w]",       # by:
])
def test_unproved_forms_refuse(tmp_path, command):
    with pytest.raises(Unsupported):
        run(SETUP + command + "\n", tmp_path)


def test_implicit_varlist_refuses_even_with_one_variable(tmp_path):
    with pytest.raises(Unsupported):
        run("set obs 2\ngenerate x = 1\nquietly summarize [iw = 1]\n", tmp_path)


@pytest.mark.parametrize("fix, why", [
    ("replace w = .a in 2", "missing weight on a usable row"),
    ("replace w = -1 in 2", "negative weight"),
    ("replace w = 0", "no positive weight total"),
    ("replace x = .", "no usable row"),
])
def test_rows_without_reference_refuse_at_the_call(tmp_path, fix, why):
    with pytest.raises(Unsupported):
        run(SETUP + fix + "\nquietly summarize x [iw = w] if keep == 1\n", tmp_path)


def test_string_variable_and_string_weight(tmp_path):
    with pytest.raises(Unsupported):
        run("set obs 2\ngenerate str3 s = \"abc\"\ngenerate w = 1\nquietly summarize s [iw = w]\n", tmp_path)
    with pytest.raises(Exception) as caught:
        run("set obs 2\ngenerate x = 1\ngenerate str3 s = \"abc\"\nquietly summarize x [iw = s]\n", tmp_path)
    assert getattr(caught.value, "rc", None) == 109


@pytest.mark.parametrize(("values", "weights", "diagnostic"), [
    ([1, 2, 3], [7e307, 7e307, 7e307], "weight total"),
    ([3, -3], [7e307, 1e307], "weighted products"),
    ([2, 3], [4e307, 4e307], "weighted sum"),
    ([1e-200, 3e-200], [1e-200, 1e-200], "weighted products"),
])
def test_out_of_range_arithmetic_refuses_through_capture(tmp_path, values, weights, diagnostic):
    src = f"set obs {len(values)}\ngenerate double x = .\ngenerate double w = .\n"
    for row, (value, weight) in enumerate(zip(values, weights), 1):
        src += f"replace x = {value} in {row}\nreplace w = {weight} in {row}\n"
    with pytest.raises(Unsupported, match=diagnostic):
        run(src + "capture quietly summarize x [iw = w]\n", tmp_path)
