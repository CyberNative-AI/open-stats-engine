"""Ungrouped `tabstat` of several variables without `columns()`: statistics as rows, variables as columns.
Invented data; expected numbers come from plain-Python arithmetic written here (math.fsum and the textbook
formulas) and every expected line is built from its parts, not copied from a log. The authors' blocks are
compared in tests/unit/logderived/test_tabstat_default_layout_logs.py."""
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
LATE = [M.SYSMISS, 5., M.SYSMISS, M.SYSMISS, 8., 1., M.SYSMISS, M.SYSMISS]
STUB, CELL = 8, 10


def _interp(extra=(), linesize=None):
    out = StringIO()
    it = Interp(out=out)
    if linesize:
        it.set_width(linesize - 1)
    variables = [
        Variable("keep", "byte", np.array(KEEP)),
        Variable("signal", "double", np.array(SIGNAL)),
        Variable("depth", "double", np.array(DEPTH)),
        Variable("late_only", "double", np.array(LATE)),
        Variable("quarterly_revenue", "double", np.array(DEPTH) / 4),
        Variable("quarterly_total", "double", np.array(DEPTH) / 8),
        Variable("word", "str3", np.array(list("abababab"), dtype=object)),
    ]
    variables += [Variable(name, "double", np.array(DEPTH) * 2) for name in extra]
    it.ds = Dataset(variables)
    return it, out


def _table(statement, **kwargs):
    it, out = _interp(**kwargs)
    it.dispatch(statement)
    return out.getvalue().split("\n")


def _present(column, selected):
    return [column[i] for i in selected if column[i] < M.SYSMISS]


def _mean(x):
    return fsum(x) / len(x)


def _sd(x):
    m = _mean(x)
    return sqrt(fsum((v - m) ** 2 for v in x) / (len(x) - 1))


def _body(lines):
    return {row.split("|")[0].strip(): row.split("|")[1].split() for row in lines if "|" in row}


def test_layout_is_built_from_its_parts():
    lines = _table("tabstat signal depth if keep == 1, stats(mean sd n)")
    k = 2
    assert lines[0] == ""
    assert lines[1] == f"{'stats':>{STUB}} |" + "".join(f"{name:>{CELL}}" for name in ("signal", "depth"))
    assert lines[2] == "-" * (STUB + 1) + "+" + "-" * (CELL * k)
    chosen = [i for i, keep in enumerate(KEEP) if keep == 1]
    x, y = _present(SIGNAL, chosen), _present(DEPTH, chosen)
    for line, stat, cells in zip(lines[3:6], ("mean", "sd", "N"), (
            (f"{_mean(x):.7g}", f"{_mean(y):.7g}"), (f"{_sd(x):.7g}", f"{_sd(y):.7g}"), (str(len(x)), str(len(y))))):
        assert line == f"{stat:>{STUB}} |" + "".join(f"{cell:>{CELL}}" for cell in cells)
    assert lines[6] == "-" * (STUB + 2 + CELL * k)
    assert lines[7:] == [""]


def test_statistics_print_in_the_order_requested_one_row_each():
    # Orders are joined from their parts: a whole stats() string can equal an author's option text.
    for order, labels in ((("mean", "sd"), ["mean", "sd"]), (("sd", "mean", "n"), ["sd", "mean", "N"]),
                          (("sd", "n"), ["sd", "N"])):
        lines = _table(f"tabstat signal depth, stats({' '.join(order)})")
        rows = [line.split("|")[0].strip() for line in lines[3:-2]]
        assert rows == labels
        assert lines[-2] == "-" * (STUB + 2 + CELL * 2)


def test_values_match_reference_arithmetic_with_if_and_in():
    lines = _table("tabstat signal depth quarterly_revenue in 2/7 if keep == 1, stats(mean sd N)")
    chosen = [i for i in range(1, 7) if KEEP[i] == 1]
    rows = _body(lines)
    for column, data in enumerate((SIGNAL, DEPTH, [d / 4 for d in DEPTH])):
        x = _present(data, chosen)
        assert float(rows["mean"][column]) == pytest.approx(_mean(x), rel=1e-6)
        assert float(rows["sd"][column]) == pytest.approx(_sd(x), rel=1e-6)
        assert rows["N"][column] == str(len(x))
    # signal has a missing value inside the selection: its count is its own.
    assert rows["N"][0] != rows["N"][1]


def test_missing_values_drop_per_variable_without_if():
    rows = _body(_table("tabstat signal depth, stats(mean n)"))
    assert rows["N"] == ["6", "8"]


def test_long_names_get_the_grouped_tables_headings():
    lines = _table("tabstat quarterly_revenue depth quarterly_total, stats(mean sd)")
    headings = lines[1].split("|")[1]
    assert [headings[i * CELL:(i + 1) * CELL] for i in range(3)] == [
        f"{'quarterly_revenue'[:6]}~{'quarterly_revenue'[-1]}".rjust(CELL), "depth".rjust(CELL),
        f"{'quarterly_total'[:6]}~{'quarterly_total'[-1]}".rjust(CELL)]


def test_the_columns_statistics_form_with_several_variables_is_unchanged():
    lines = _table("tabstat signal depth, stats(mean sd) columns(statistics)")
    assert lines[1] == f"{'variable':>12} |" + f"{'mean':>{CELL}}{'sd':>{CELL}}"
    assert [row.split("|")[0].strip() for row in lines[3:5]] == ["signal", "depth"]


def test_one_variable_without_columns_is_unchanged():
    assert _table("tabstat depth, stats(mean sd)")[1] == f"{'variable':>12} |" + f"{'mean':>{CELL}}{'sd':>{CELL}}"


def test_full_width_table_fits_and_one_more_variable_refuses():
    names = [f"v{i}" for i in range(8)]
    # Linesize 80 leaves room for six 10-wide columns after the 10-wide stub and the 10 spare.
    it, out = _interp(extra=names, linesize=80)
    it.dispatch("tabstat v0 v1 v2 v3 v4 v5, stats(mean sd)")
    assert out.getvalue().split("\n")[2] == "-" * (STUB + 1) + "+" + "-" * (CELL * 6)
    it, out = _interp(extra=names, linesize=80)
    with pytest.raises(Unsupported, match="more than one panel"):
        it.dispatch("tabstat v0 v1 v2 v3 v4 v5 v6, stats(mean sd)")
    assert out.getvalue() == ""


@pytest.mark.parametrize("stat", ["min", "max", "semean"])
def test_statistics_whose_row_text_no_open_log_shows_are_refused(stat):
    it, out = _interp()
    with pytest.raises(Unsupported, match=f"statistic {stat}: no open log prints its row"):
        it.dispatch(f"tabstat signal depth, stats(mean {stat})")
    assert out.getvalue() == ""


@pytest.mark.parametrize(("statement", "pattern"), [
    ("signal depth, stats(mean)", "one statistic"),
    ("signal depth, stats(mean mean)", "repeated statistic"),
    ("signal depth, stats(mean sd) columns(variables)", r"columns\(\) other than statistics"),
    ("signal depth, stats(mean sd) format(%9.3f)", "option format"),
    ("signal depth, stats(mean sd) save", "option save"),
    ("signal depth, stats(mean sd) casewise", "option casewise"),
    ("signal depth, stats(mean sd) notable", "option notable"),
    ("signal depth", "requires one stats"),
    ("signal depth, stats(mean sd) by(keep)", "by"),
    ("signal [fw=keep], stats(mean sd)", "weights"),
    ("word depth, stats(mean sd)", "string variable"),
    ("signal depth, stats(median sd)", "statistic median has no witnessed layout"),
    # No observation or one observation leaves a missing mean or sd; no open log prints that in this layout.
    ("late_only depth if keep == 0, stats(mean sd)", "fewer than two observations"),
    ("signal depth if depth > 100, stats(mean sd)", "fewer than two observations"),
])
def test_unwitnessed_shapes_refuse_and_print_nothing(statement, pattern):
    it, out = _interp()
    with pytest.raises(Unsupported, match=pattern):
        it.dispatch(f"tabstat {statement}")
    assert out.getvalue() == ""


def test_two_long_names_with_the_same_cut_refuse():
    it, out = _interp(extra=["growth_rate_a", "growth_ratio_a"])
    with pytest.raises(Unsupported, match="not all digits"):
        it.dispatch("tabstat growth_rate_a growth_ratio_a, stats(mean sd)")
    assert out.getvalue() == ""


def test_a_heading_that_depends_on_the_variables_in_memory_refuses():
    # In the table alone the name keeps its whole numeric tail; with the sibling in memory it would not.
    it, out = _interp(extra=["wage_sct91", "wage_cct91"])
    with pytest.raises(Unsupported, match="heading depends on whether other variables in memory"):
        it.dispatch("tabstat wage_sct91 depth, stats(mean sd)")
    assert out.getvalue() == ""

