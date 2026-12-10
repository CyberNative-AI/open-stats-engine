"""Fixture for the grouped `tabstat` extension: invented data, layouts from two open packages.

Witnesses (open list, CC0): MBPNVO (several variables as columns, one statistic) and 29188 (one variable,
statistics as columns, a value-labelled group, `format()`). The authors' own blocks are compared in
tests/unit/logderived/test_tabstat_by_logs.py; nothing from their logs is copied here.

The refusal tests cover layouts the two packages do not settle.
Expected numbers are computed here with the statistics module, separately from the engine.
"""
from io import StringIO
from pathlib import Path
import statistics
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine"))

from ose import commands  # noqa: E402,F401
from ose import missing as M  # noqa: E402
from ose.dataset import Dataset, Variable  # noqa: E402
from ose.errors import Unsupported  # noqa: E402
from ose.interp import Interp  # noqa: E402

def _run(variables, statement, value_labels=None, linesize=None):
    output = StringIO()
    interpreter = Interp(out=output)
    interpreter.ds = Dataset(variables, value_labels=value_labels or {})
    if linesize:
        interpreter.exec_line(f"set linesize {linesize}")
        output.seek(0)
        output.truncate()
    interpreter.dispatch(statement)
    return output.getvalue().split("\n")


# -- by-variable label in the heading (both packages print it; built with the label patch) ------------------------

def test_heading_names_the_by_variable_label():
    lines = _run([
        Variable("signal", "double", np.array([1.5, 2.5, 4.0])),
        Variable("arm_code", "int", np.array([1., 2., 1.]), label="Arm of trial"),
    ], "tabstat signal, by(arm_code)")
    assert lines[1:3] == ["Summary for variables: signal", "     by categories of: arm_code (Arm of trial)"]


# -- several variables as columns, one statistic (MBPNVO) ---------------------------------------------------

def _panel():
    m = M.SYSMISS
    return [
        Variable("wave", "int", np.array([3., 3., 5., 5., 3., 7.]), label="Survey wave"),
        Variable("hours", "double", np.array([2.0, 4.0, 1.5, m, 6.0, m])),
        Variable("income_total", "double", np.array([10.0, m, 6.0, 2.0, 14.0, m])),
    ]


SPLIT = "-" * 9 + "+" + "-" * 20


def test_variables_as_columns_count():
    # rows: wave 3 -> hours 2, 4, 6 and income 10, 14; wave 5 -> 1.5 and 6, 2; wave 7 -> none
    assert _run(_panel(), "tabstat hours income_total, by(wave) stat(N)")[:13] == [
        "", "Summary statistics: N", "  by categories of: wave (Survey wave)", "",
        "    wave |     hours  income~l", SPLIT,
        "       3 |         3         2",
        "       5 |         1         2",
        "       7 |         0         0",
        SPLIT,
        "   Total |         4         4",
        "-" * 30, "",
    ]


def test_variables_as_columns_default_mean_and_empty_group():
    hours = {3: [2.0, 4.0, 6.0], 5: [1.5]}
    income = {3: [10.0, 14.0], 5: [6.0, 2.0]}
    mean = statistics.fmean
    assert (mean(hours[3]), mean(hours[5]), mean(hours[3] + hours[5])) == (4.0, 1.5, 3.375)
    assert (mean(income[3]), mean(income[5]), mean(income[3] + income[5])) == (12.0, 4.0, 8.0)
    assert _run(_panel(), "tabstat hours income_total, by(wave)")[1:12] == [
        "Summary statistics: mean", "  by categories of: wave (Survey wave)", "",
        "    wave |     hours  income~l", SPLIT,
        "       3 |         4        12",
        "       5 |       1.5         4",
        "       7 |         .         .",
        SPLIT,
        "   Total |     3.375         8",
        "-" * 30,
    ]


# -- one variable, statistics as columns, value-labelled group, format() (29188) -------------------------

TIERS = {1: [1.0, 2.0, 4.0], 2: [10.4, 11.0, 13.0, 16.8], 3: [6.0, 7.6]}
TIER_LABELS = {1: "short", 2: "a label that runs past sixteen", 3: "mid label"}


def _tiers():
    codes = [code for code, sample in TIERS.items() for _ in sample]
    values = [x for sample in TIERS.values() for x in sample]
    return [
        Variable("qx_level", "double", np.array(values)),
        Variable("tier", "float", np.array(codes, dtype=float), label="Service tier", vlabel="tierlbl"),
    ], {"tierlbl": dict(TIER_LABELS)}


def test_statistics_as_columns_with_value_labels_and_fixed_format():
    variables, labels = _tiers()
    lines = _run(variables, "tabstat qx_level, by(tier) stats(mean sd min max) format(%3.1f)", labels)
    width = 16  # the longest label, cut to its first 16 characters
    rows = []
    for code, sample in TIERS.items():
        stats = (statistics.fmean(sample), statistics.stdev(sample), min(sample), max(sample))
        assert all(s >= 1 for s in stats)  # no witness yet for a fixed format below 1
        rows.append(f"{TIER_LABELS[code][:width]:>{width}} |" + "".join(f"{s:>10.1f}" for s in stats))
    every = [x for sample in TIERS.values() for x in sample]
    total = (statistics.fmean(every), statistics.stdev(every), min(every), max(every))
    split = "-" * (width + 1) + "+" + "-" * 40
    assert lines[1:] == [
        "Summary for variables: qx_level", "     by categories of: tier (Service tier)", "",
        f"{'tier':>{width}} |      mean        sd       min       max", split,
        *rows, split,
        f"{'Total':>{width}} |" + "".join(f"{s:>10.1f}" for s in total),
        "-" * len(split), "",
    ]


def test_statistics_as_columns_sum():
    variables, labels = _tiers()
    variables[0] = Variable("visits", "double", np.array([3., 1., 2., 40., 25., 17., 9., 5., 8.]))
    lines = _run(variables, "tabstat visits, by(tier) stats(sum)", labels)
    split = "-" * 17 + "+" + "-" * 10
    assert lines[4:11] == [
        f"{'tier':>16} |       sum", split,
        f"{'short':>16} |         6", f"{'a label that run':>16} |        91", f"{'mid label':>16} |        13",
        split, f"{'Total':>16} |       110",
    ]


# -- refusals: layouts the two packages do not settle --------------------------------------------------------

def _many(names):
    return [Variable("wave", "int", np.array([1., 2., 1.]))] + [
        Variable(name, "double", np.array([1.0, 2.0, 3.0])) for name in names]


@pytest.mark.parametrize(("variables", "statement", "value_labels", "linesize"), [
    # several variables and several statistics together: neither package prints it
    (_panel(), "tabstat hours income_total, by(wave) stat(mean sd)", None, None),
    # wider than linesize - 10: MBPNVO's one wrap places the break between 161 and 170 at linesize 170
    (_many([f"v{i}" for i in range(7)]), "tabstat v0-v6, by(wave) stat(N)", None, 80),
    # a long name ending in a digit: three in MBPNVO kept two final digits by a rule we could not find
    (_many(["earnings_y2010"]) + _many(["hours"])[1:], "tabstat hours earnings_y2010, by(wave)", None, None),
    # a labelled group with a code that has no label
    (_tiers()[0], "tabstat qx_level, by(tier) stats(mean)", {"tierlbl": {1: "short", 2: "mid"}}, None),
    # columns(): neither package uses it
    (_panel(), "tabstat hours income_total, by(wave) columns(statistics)", None, None),
    # a non-ASCII value label: cut and padding by characters or by display columns is not witnessed
    (_tiers()[0], "tabstat qx_level, by(tier) stats(mean)", {"tierlbl": {1: "kleine Gruppe", 2: "mittlere Gruppe", 3: "gro\u00dfe Gruppe"}}, None),
    # a fixed-format cell filling all ten columns would touch the next cell: no witness
    (_tiers()[0], "tabstat qx_level, by(tier) stats(sum) format(%10.7f)", _tiers()[1], None),
])
def test_unsettled_layouts_refuse_and_print_nothing(variables, statement, value_labels, linesize):
    output = StringIO()
    interpreter = Interp(out=output)
    interpreter.ds = Dataset(variables, value_labels=value_labels or {})
    if linesize:
        interpreter.exec_line(f"set linesize {linesize}")
        output.seek(0)
        output.truncate()
    with pytest.raises(Unsupported):
        interpreter.dispatch(statement)
    assert output.getvalue() == ""
