from io import StringIO
from math import fsum
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine"))

from ose import commands  # noqa: E402,F401
from ose import missing as M  # noqa: E402
from ose.dataset import Dataset, UnwitnessedLabel, Variable  # noqa: E402
from ose.errors import Unsupported  # noqa: E402
from ose.interp import Interp  # noqa: E402


def _fixture():
    output = StringIO()
    interpreter = Interp(out=output)
    interpreter.ds = Dataset([
        Variable("signal", "double", np.array([7.25, M.SYSMISS, 13.5, 4.75, M.EXT["d"], 17.875, 9.125])),
        Variable("cohort_code", "int", np.array([31., 3., -7., 31., 31., -7., 31.])),
        Variable("word", "str3", np.array(list("bababab"), dtype=object)),
    ])
    return interpreter, output


def test_grouped_mean_includes_empty_group_and_uses_observations_for_total():
    interpreter, output = _fixture()
    interpreter.dispatch("tabstat signal, by(cohort_code)")

    lines = output.getvalue().splitlines()
    split_rule = "-" * 12 + "+" + "-" * 10
    assert lines[:6] == [
        "", "Summary for variables: signal", "     by categories of: cohort_code", "",
        "cohort_code |      mean", split_rule,
    ]
    assert lines[-3] == split_rule
    assert lines[-1] == "-" * len(split_rule)
    rows = [tuple(cell.strip() for cell in row.split("|")) for row in (*lines[6:9], lines[-2])]
    assert [label for label, _ in rows] == ["-7", "3", "31", "Total"]
    assert rows[1][1] == "."
    groups = ([13.5, 17.875], [7.25, 4.75, 9.125])
    total = groups[0] + groups[1]
    for index, sample in zip((0, 2, 3), (*groups, total)):
        assert float(rows[index][1]) == pytest.approx(fsum(sample) / len(sample), abs=5e-7)


@pytest.mark.parametrize(("statement", "reason"), [
    ("signal [fw=cohort_code], by(cohort_code)", "weights"),
    ("signal, by(word)", "string variable"),
    ("word, by(cohort_code)", "string summary variable"),
    ("signal, by", "one variable"),
    ("signal, by(cohort_code word)", "one variable"),
    ("signal, by(cohort_code) save", "option save"),
    ("signal, by(cohort_code) long", "option long"),
    ("signal, by(cohort_code) nototal", "option nototal"),
    ("signal, by(cohort_code) columns(statistics)", "option columns"),
])
def test_grouped_tabstat_refusals_do_not_print_a_partial_table(statement, reason):
    interpreter, output = _fixture()
    with pytest.raises(Unsupported, match=reason):
        interpreter.dispatch(f"tabstat {statement}")
    assert output.getvalue() == ""


@pytest.mark.parametrize(("statement", "title", "columns", "total"), [
    ("signal, by(cohort_code) format(%8.2f)", "Summary for variables: signal", ["mean"], ["10.50"]),
    ("signal, by(cohort_code) stats(mean)", "Summary for variables: signal", ["mean"], ["10.5"]),
    ("signal cohort_code, by(cohort_code)", "Summary statistics: mean", ["signal", "cohort~e"], ["10.5", "16.14286"]),
])
def test_grouped_tabstat_witnessed_options(statement, title, columns, total):
    interpreter, output = _fixture()
    interpreter.dispatch("tabstat " + statement)
    lines = output.getvalue().splitlines()
    assert lines[1] == title
    assert lines[4].split("|")[1].split() == columns
    assert lines[-2].split("|")[1].split() == total


@pytest.mark.parametrize(("group_name", "codes", "reason"), [
    ("a_rather_long_group", [1., 2., 1.], "longer than 16"),
])
def test_grouped_tabstat_refuses_unwitnessed_group_column_widths(group_name, codes, reason):
    output = StringIO()
    interpreter = Interp(out=output)
    interpreter.ds = Dataset([
        Variable("signal", "double", np.array([1.5, 2.5, 4.0])),
        Variable(group_name, "int", np.array(codes)),
    ])
    with pytest.raises(Unsupported, match=reason):
        interpreter.dispatch(f"tabstat signal, by({group_name})")
    assert output.getvalue() == ""


@pytest.mark.parametrize(("group_name", "codes"), [("g", [1., 2., 1.]), ("wave", [10., 200., 10.])])
def test_grouped_tabstat_pads_an_unlabelled_group_column_to_eight(group_name, codes):
    # Census, single variable with statistics as columns: 33 of 33 tables of unlabelled codes pad to 8.
    output = StringIO()
    interpreter = Interp(out=output)
    interpreter.ds = Dataset([
        Variable("signal", "double", np.array([1.5, 2.5, 4.0])),
        Variable(group_name, "int", np.array(codes)),
    ])
    interpreter.dispatch(f"tabstat signal, by({group_name})")
    lines = output.getvalue().splitlines()
    assert lines[4] == f"{group_name:>8} |      mean"
    assert lines[5] == "-" * 9 + "+" + "-" * 10
    assert lines[-2] == f"{'Total':>8} |" + lines[-2].split("|")[1]


def test_grouped_tabstat_refuses_a_value_labelled_group_column_narrower_than_eight():
    # The same census prints value-labelled groups with no floor: not built here.
    output = StringIO()
    interpreter = Interp(out=output)
    interpreter.ds = Dataset([
        Variable("signal", "double", np.array([1.5, 2.5, 4.0])),
        Variable("g", "int", np.array([1., 2., 1.]), vlabel="glbl"),
    ], value_labels={"glbl": {1: "a", 2: "b"}})
    with pytest.raises(Unsupported, match="value-labelled group column narrower than 8"):
        interpreter.dispatch("tabstat signal, by(g)")
    assert output.getvalue() == ""


@pytest.mark.parametrize(("label", "group_heading"), [
    ("", "     by categories of: arm_code"),
    ("Arm of trial", "     by categories of: arm_code (Arm of trial)"),
])
def test_grouped_tabstat_heading_keeps_the_group_column_at_name_width(label, group_heading):
    output = StringIO()
    interpreter = Interp(out=output)
    interpreter.ds = Dataset([
        Variable("signal", "double", np.array([1.5, 2.5, 4.0])),
        Variable("arm_code", "int", np.array([1., 2., 1.]), label=label),
    ])
    interpreter.dispatch("tabstat signal, by(arm_code)")
    lines = output.getvalue().splitlines()
    assert lines[1:3] == ["Summary for variables: signal", group_heading]
    assert lines[4] == "arm_code |      mean"
    assert lines[5] == "-" * 9 + "+" + "-" * 10
    assert lines[-2].startswith("   Total |")


def test_grouped_tabstat_refuses_an_unknown_variable_label_before_printing():
    interpreter, output = _fixture()
    interpreter.ds.find("cohort_code").label = UnwitnessedLabel("unknown grouping variable label")

    with pytest.raises(Unsupported, match="unknown grouping variable label"):
        interpreter.dispatch("tabstat signal, by(cohort_code)")

    assert output.getvalue() == ""


def _heading_fixture(*extra):
    output = StringIO()
    interpreter = Interp(out=output)
    interpreter.ds = Dataset([
        Variable("signal", "double", np.array([1.5, 2.5, 4.0])),
        Variable("harvest_total", "double", np.array([3.0, 5.0, 8.0])),
        *[Variable(name, "double", np.array([0.0, 1.0, 0.0])) for name in extra],
        Variable("cohort_code", "int", np.array([1., 2., 1.])),
    ])
    return interpreter, output


def test_grouped_tabstat_heading_unique_in_memory_prints_the_short_form():
    interpreter, output = _heading_fixture("harvest_rate")
    interpreter.dispatch("tabstat signal harvest_total, by(cohort_code)")
    assert output.getvalue().splitlines()[4].split("|")[1].split() == ["signal", "harves~l"]


@pytest.mark.parametrize("sibling", ["harvest_level", "harvestl", "harves_al"])
def test_grouped_tabstat_refuses_a_heading_pattern_another_variable_in_memory_matches(sibling):
    # The sibling is not in the table; counting it would need letters beyond the last one (no witness), and the
    # open log fits both counts.
    interpreter, output = _heading_fixture(sibling)
    with pytest.raises(Unsupported, match="not all digits|heading depends on whether other variables in memory"):
        interpreter.dispatch("tabstat signal harvest_total, by(cohort_code)")
    assert output.getvalue() == ""
