"""Ungrouped `tabstat` with `if`/`in` and a statistics list. Invented data; the expected numbers come from
plain-Python arithmetic written here (math.fsum and the textbook formulas), not from the engine."""
from io import StringIO
from math import fsum, sqrt
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine"))

from ose import commands  # noqa: E402,F401
from ose import missing as M  # noqa: E402
from ose.dataset import Dataset, Variable  # noqa: E402
from ose.errors import Unsupported  # noqa: E402
from ose.interp import Interp  # noqa: E402

KEEP = [1., 1., 0., 1., 1., 0., 1., 1.]
SIGNAL = [7.25, M.SYSMISS, 13.5, 4.75, M.EXT["d"], 17.875, 9.125, 2.5]
DEPTH = [3., 6., 9., 12., 15., 18., 21., 24.]
EMPTY_UNDER_IF = [M.SYSMISS, 5., M.SYSMISS, M.SYSMISS, 8., 1., M.SYSMISS, M.SYSMISS]
NARROW = 12


def _interp(linesize=None):
    out = StringIO()
    it = Interp(out=out)
    if linesize:
        it.set_width(linesize - 1)
    it.ds = Dataset([
        Variable("keep", "byte", np.array(KEEP)),
        Variable("signal", "double", np.array(SIGNAL)),
        Variable("depth", "double", np.array(DEPTH)),
        Variable("late_only", "double", np.array(EMPTY_UNDER_IF)),
        Variable("quarterly_revenue_total", "double", np.array(DEPTH) / 4),
        Variable("word", "str3", np.array(list("abababab"), dtype=object)),
    ])
    return it, out


def _table(statement):
    it, out = _interp()
    it.dispatch(statement)
    return out.getvalue().split("\n")


def _rows(lines):
    return {row.split("|")[0].strip(): row.split("|")[1].split() for row in lines if "|" in row}


def _present(column, selected):
    return [column[i] for i in selected if column[i] < M.SYSMISS]


def _mean(x):
    return fsum(x) / len(x)


def _sd(x):
    m = _mean(x)
    return sqrt(fsum((v - m) ** 2 for v in x) / (len(x) - 1))


def _semean(x):
    return _sd(x) / sqrt(len(x))


def test_mean_and_semean_with_if_match_reference():
    lines = _table("tabstat signal depth if keep == 1, stats(mean semean) columns(statistics)")
    chosen = [i for i, k in enumerate(KEEP) if k == 1]
    rows = _rows(lines)
    for name, column in (("signal", SIGNAL), ("depth", DEPTH)):
        x = _present(column, chosen)
        assert float(rows[name][0]) == pytest.approx(_mean(x), rel=1e-7)
        assert float(rows[name][1]) == pytest.approx(_semean(x), rel=1e-7)


def test_layout_widths_and_rules():
    lines = _table("tabstat signal depth if keep == 1, stats(mean semean) columns(statistics)")
    assert lines[0] == ""
    assert lines[1] == f"{'variable':>12} |" + f"{'mean':>10}{'se(mean)':>10}"
    assert lines[2] == "-" * 13 + "+" + "-" * 20
    assert lines[-2] == "-" * 34
    assert all(row.startswith(f"{name:>12} |") for row, name in zip(lines[3:5], ("signal", "depth")))
    # Every statistic is a column 10 wide, right-aligned, with the name as typed in the open logs.
    four = _table("tabstat signal depth, stats(n mean sd max) columns(s)")
    assert four[1] == "    variable |         N      mean        sd       max"
    assert four[2] == "-" * 13 + "+" + "-" * 40 and four[-2] == "-" * 54


def test_in_range_and_if_together():
    lines = _table("tabstat signal depth in 2/7 if keep == 1, stats(mean sd n) columns(statistics)")
    rows = _rows(lines)
    chosen = [i for i in range(1, 7) if KEEP[i] == 1]
    x = _present(SIGNAL, chosen)
    assert rows["signal"][2] == str(len(x)) and len(x) == 2
    assert float(rows["signal"][0]) == pytest.approx(_mean(x), rel=1e-7)
    assert float(rows["signal"][1]) == pytest.approx(_sd(x), rel=1e-7)
    assert float(rows["depth"][0]) == pytest.approx(_mean([DEPTH[i] for i in chosen]), rel=1e-7)


def test_missing_values_are_dropped_per_variable():
    rows = _rows(_table("tabstat signal depth, stats(n mean) columns(s)"))
    assert rows["signal"][0] == "6" and rows["depth"][0] == "8"


def test_variable_all_missing_under_if_prints_empty_cells():
    lines = _table("tabstat late_only depth if keep == 0, stats(n mean sd semean max) columns(s)")
    rows = _rows(lines)
    # keep == 0 holds in rows 3 and 6: late_only has one value (1.), depth has two.
    assert rows["late_only"] == ["1", "1", ".", ".", "1"]
    lines = _table("tabstat late_only depth if keep == 0 & depth > 100, stats(n mean) columns(s)")
    assert _rows(lines) == {"variable": ["N", "mean"], "late_only": ["0", "."], "depth": ["0", "."]}


def test_one_value_has_no_sd():
    rows = _rows(_table("tabstat depth if depth == 9, stats(mean sd semean) columns(s)"))
    assert rows["depth"] == ["9", ".", "."]


def test_single_variable_without_columns_uses_the_same_table():
    assert _table("tabstat depth if keep == 1, stats(mean semean)") == _table(
        "tabstat depth if keep == 1, stats(mean semean) columns(statistics)")
    assert _table("tabstat depth, statistics (mean semean)") == _table("tabstat depth, stats(mean semean)")


def test_long_name_gets_the_usual_abbreviation():
    lines = _table("tabstat quarterly_revenue_total depth, stats(mean sd) columns(s)")
    assert lines[3].startswith("quarterly_~l |")


def test_n_min_mean_max_with_columns_prints_the_same_wording():
    lines = _table("tabstat signal depth if keep == 1, stats(n min mean max) columns(s)")
    assert lines[1] == f"{'variable':>12} |" + "".join(f"{key:>10}" for key in ("N", "min", "mean", "max"))
    rows = _rows(lines)
    x = _present(SIGNAL, [i for i, k in enumerate(KEEP) if k == 1])
    assert rows["signal"][0] == str(len(x)) and float(rows["signal"][2]) == pytest.approx(_mean(x), rel=1e-7)
    assert _table("tabstat signal depth, stats(n min mean max) columns(s)")[1].startswith("    variable |")


@pytest.mark.parametrize("stat", ["sum", "median", "p50", "count", "cv", "variance", "skewness", "range", "iqr"])
def test_unwitnessed_statistic_is_refused_by_name(stat):
    it, out = _interp()
    with pytest.raises(Unsupported, match=f"statistic {stat} has no witnessed layout"):
        it.dispatch(f"tabstat signal depth, stats(mean {stat}) columns(statistics)")
    assert out.getvalue() == ""


@pytest.mark.parametrize(("statement", "pattern"), [
    ("signal depth, stats(mean) columns(s)", "one statistic"),
    ("signal depth, stats(mean mean) columns(s)", "repeated statistic"),
    ("signal depth, stats(mean sd) columns(variables)", r"columns\(\) other than statistics"),
    ("signal depth, columns(s)", "requires one stats"),
    ("signal depth, stats(mean sd) columns(s) format(%9.3f)", "option format"),
    ("signal depth, stats(mean sd) columns(s) save", "option save"),
    ("signal depth, stats(mean sd) columns(s) casewise", "option casewise"),
    ("signal [fw=keep], stats(mean sd) columns(s)", "weights"),
    ("signal depth, stats(mean sd) columns(s) by(keep)", "by"),
    ("word depth, stats(mean sd) columns(s)", "string variable"),
    ("signal depth using x, stats(mean sd) columns(s)", "using"),
])
def test_other_shapes_still_refuse_and_print_nothing(statement, pattern):
    it, out = _interp()
    with pytest.raises(Unsupported, match=pattern):
        it.dispatch(f"tabstat {statement}")
    assert out.getvalue() == ""


def test_table_wider_than_one_panel_refuses():
    it, out = _interp(linesize=60)
    with pytest.raises(Unsupported, match="more than one panel"):
        it.dispatch("tabstat signal depth, stats(n mean sd semean min max) columns(s)")
    assert out.getvalue() == ""


def test_range_error_refuses_instead_of_printing_infinity():
    it, out = _interp()
    it.ds = Dataset([Variable("huge", "double", np.array([1.5e307, 1.6e307, -1.7e307, 1.2e307]))])
    with pytest.raises(Unsupported, match="outside the numeric range"):
        it.dispatch("tabstat huge, stats(mean sd) columns(s)")
    assert out.getvalue() == ""
