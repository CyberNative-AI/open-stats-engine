"""Grouped `tabstat` with `if` and `in`, and `semean` among the grouped statistics: invented data.

Layouts come from two open packages (see tests/unit/logderived/test_tabstat_stats_logs.py, which compares the
authors' own blocks); nothing from their logs is copied here, and every header is built from its parts.
Expected numbers come from a plain-Python reference written below, apart from the engine: it picks the rows
first, groups them, and uses n - 1 for the standard deviation and sd / sqrt(n) for the standard error.
"""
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

MISSING = M.SYSMISS
X = [2.0, 4.0, 9.0, 5.5, 7.0, 1.5, 8.0, 3.25, MISSING, 6.0]
ARM = [1, 1, 2, 2, 2, 3, 3, 3, 3, 4]
KEEP = [1, 1, 1, 0, 1, 1, 0, 1, 1, 0]


def _interp(variables=None, value_labels=None):
    out = StringIO()
    it = Interp(out=out)
    it.ds = Dataset(variables or [
        Variable("score", "double", np.array(X)),
        Variable("arm_code", "int", np.array(ARM, dtype=float)),
        Variable("keep", "byte", np.array(KEEP, dtype=float)),
    ], value_labels=value_labels or {})
    return it, out


def _printed(statement, **kw):
    it, out = _interp(**kw)
    it.dispatch(statement)
    return out.getvalue().split("\n")


# -- plain-Python reference ----------------------------------------------------------------------------------

def _stat(values, name):
    v = [x for x in values if x < MISSING]
    n = len(v)
    if name == "N":
        return n
    if name == "mean":
        return fsum(v) / n if n else None
    if name in ("sd", "se"):
        if n < 2:
            return None
        m = fsum(v) / n
        sd = sqrt(fsum((x - m) ** 2 for x in v) / (n - 1))
        return sd if name == "sd" else sd / sqrt(n)
    raise AssertionError(name)


def _reference(rows, names):
    """rows: [(group, x)] already selected. Returns ({group: [stats]}, [total stats])."""
    groups = {}
    for g, x in rows:
        groups.setdefault(g, []).append(x)
    table = {g: [_stat(v, n) for n in names] for g, v in sorted(groups.items())}
    return table, [_stat([x for _, x in rows], n) for n in names]


def _cells(lines):
    """label -> list of cell texts, for every table row of the output."""
    return {line.split("|")[0].strip(): line.split("|")[1].split() for line in lines if "|" in line}


def _check(lines, want, names):
    table, total = want
    cells = _cells(lines)
    assert list(cells)[1:] == [*(str(g) for g in table), "Total"]  # first key is the header row
    for label, expected in [*((str(g), v) for g, v in table.items()), ("Total", total)]:
        assert len(cells[label]) == len(expected)
        for name, text, value in zip(names, cells[label], expected):
            if value is None:
                assert text == "."
            elif name == "N":
                assert text == str(value)
            else:
                assert float(text) == pytest.approx(value, rel=1e-6)


def _rows(selected):
    return [(ARM[i], X[i]) for i in selected]


def _where(test):
    return [i for i in range(len(X)) if test(i)]


NAMES = ("mean", "sd", "se", "N")
STATEMENT = "stats(mean sd semean n)"


# -- `if`, `in` and the groups they leave --------------------------------------------------------------------

def test_an_if_that_removes_a_whole_group_leaves_no_row_for_it():
    lines = _printed(f"tabstat score if arm_code != 2, by(arm_code) {STATEMENT}")
    selected = _where(lambda i: ARM[i] != 2)
    assert {ARM[i] for i in selected} == {1, 3, 4}
    _check(lines, _reference(_rows(selected), NAMES), NAMES)


def test_an_in_range_selects_by_position_and_drops_the_group_it_misses():
    lines = _printed(f"tabstat score in 4/8, by(arm_code) {STATEMENT}")
    selected = [3, 4, 5, 6, 7]
    _check(lines, _reference(_rows(selected), NAMES), NAMES)
    assert "1" not in _cells(lines)


def test_if_and_in_together_use_the_rows_both_pick():
    lines = _printed(f"tabstat score if keep == 1 in 2/9, by(arm_code) {STATEMENT}")
    selected = [i for i in range(1, 9) if KEEP[i] == 1]
    _check(lines, _reference(_rows(selected), NAMES), NAMES)


def test_the_total_row_is_over_the_selected_rows_only():
    lines = _printed("tabstat score if keep == 1, by(arm_code) stats(mean N)")
    kept = [X[i] for i in _where(lambda i: KEEP[i] == 1) if X[i] < MISSING]
    total = _cells(lines)["Total"]
    assert float(total[0]) == pytest.approx(fsum(kept) / len(kept), rel=1e-6)
    assert total[1] == str(len(kept))
    # the dropped rows would have moved it: 2 of the 10 observations are outside the qualifier
    everything = [x for x in X if x < MISSING]
    assert len(kept) < len(everything)


def test_a_group_whose_selected_rows_are_all_missing_keeps_its_row():
    lines = _printed("tabstat score if arm_code == 3 | arm_code == 4, by(arm_code) stats(N mean)")
    cells = _cells(lines)
    assert cells["3"] == ["3", "4.25"]
    it, out = _interp()
    it.ds.find("score").data[[5, 6, 7, 8]] = MISSING
    it.dispatch("tabstat score if arm_code == 3 | arm_code == 4, by(arm_code) stats(N mean)")
    assert _cells(out.getvalue().split("\n"))["3"] == ["0", "."]


def test_an_if_equal_to_the_always_true_expression_is_the_unqualified_table():
    assert _printed(f"tabstat score if 1, by(arm_code) {STATEMENT}") == _printed(f"tabstat score, by(arm_code) {STATEMENT}")


def test_a_row_with_a_missing_group_code_is_in_no_group_and_not_in_the_total():
    it, out = _interp()
    it.ds.find("arm_code").data[[0, 6]] = MISSING  # rows 1 and 7: one kept by the qualifier, one not
    it.dispatch(f"tabstat score if keep == 1, by(arm_code) {STATEMENT}")
    selected = [i for i in _where(lambda i: KEEP[i] == 1) if i != 0]
    rows = [(ARM[i], X[i]) for i in selected]
    _check(out.getvalue().split("\n"), _reference(rows, NAMES), NAMES)


def test_every_selected_group_code_missing_refuses_without_printing():
    it, out = _interp()
    it.ds.find("arm_code").data[:] = MISSING
    with pytest.raises(Unsupported, match="no row left"):
        it.dispatch("tabstat score if keep == 1, by(arm_code)")
    assert out.getvalue() == ""


# -- semean ----------------------------------------------------------------------------------------------------

def test_semean_prints_a_missing_value_for_a_group_of_one_and_its_own_header():
    lines = _printed("tabstat score if arm_code == 1 | arm_code == 4, by(arm_code) stats(mean semean)")
    header = lines[4]
    assert header.split("|")[1].split() == ["mean", "se(mean)"]
    cells = _cells(lines)
    assert cells["4"] == ["6", "."]  # one observation: n - 1 is zero
    one, total = _reference([(1, 2.0), (1, 4.0), (4, 6.0)], ("mean", "se"))
    assert float(cells["1"][1]) == pytest.approx(one[1][1], rel=1e-6)
    assert float(cells["Total"][1]) == pytest.approx(total[1], rel=1e-6)


def test_semean_without_a_qualifier_uses_every_nonmissing_row():
    lines = _printed("tabstat score, by(arm_code) stats(semean)")
    table, total = _reference(list(zip(ARM, X)), ("se",))
    cells = _cells(lines)
    assert cells["3"] == ["."] or float(cells["3"][0]) == pytest.approx(table[3][0], rel=1e-6)
    assert float(cells["Total"][0]) == pytest.approx(total[0], rel=1e-6)


def test_semean_of_several_variables_as_columns_refuses_without_printing():
    it, out = _interp()
    with pytest.raises(Unsupported, match="several variables and semean"):
        it.dispatch("tabstat score keep, by(arm_code) stats(semean)")
    assert out.getvalue() == ""


# -- refusals that stay or are new ---------------------------------------------------------------------------------

def test_an_if_that_selects_no_row_refuses_without_printing():
    it, out = _interp()
    with pytest.raises(Unsupported, match="no row left"):
        it.dispatch("tabstat score if keep == 7, by(arm_code)")
    assert out.getvalue() == ""


@pytest.mark.parametrize(("statement", "reason"), [
    ("score if keep == 1 [fw=keep], by(arm_code)", "weights"),
    ("score if keep == 1, by(arm_code) save", "option save"),
    ("score if keep == 1, by(arm_code) nototal", "option nototal"),
    ("score if keep == 1, by(arm_code) columns(statistics)", "option columns"),
])
def test_the_options_the_plain_grouped_table_refuses_still_refuse_under_if(statement, reason):
    it, out = _interp()
    with pytest.raises(Unsupported, match=reason):
        it.dispatch(f"tabstat {statement}")
    assert out.getvalue() == ""


def test_a_by_prefix_still_refuses_under_if():
    it, out = _interp()
    with pytest.raises(Unsupported, match="by prefix"):
        it.dispatch("bysort keep: tabstat score if arm_code < 3, by(arm_code)")
    assert out.getvalue() == ""


def _labelled(codes_label):
    return [
        Variable("score", "double", np.array(X)),
        Variable("arm_code", "int", np.array(ARM, dtype=float), vlabel="armlbl"),
    ], {"armlbl": codes_label}


def test_a_removed_group_whose_label_is_wider_than_the_table_refuses():
    variables, labels = _labelled({1: "one", 2: "two", 3: "three", 4: "a label of some length"})
    it, out = _interp(variables, labels)
    it.dispatch("tabstat score, by(arm_code) stats(mean)")  # kept: the wide label sets the width
    assert max(len(line) for line in out.getvalue().split("\n")) > 30
    it, out = _interp(variables, labels)
    with pytest.raises(Unsupported, match="removed group wider"):
        it.dispatch("tabstat score if arm_code < 4, by(arm_code) stats(mean)")
    assert out.getvalue() == ""


def test_a_removed_group_that_does_not_change_the_width_prints():
    variables, labels = _labelled({1: "one", 2: "two", 3: "three", 4: "four"})
    it, out = _interp(variables, labels)
    it.dispatch("tabstat score if arm_code < 4, by(arm_code) stats(mean)")
    cells = _cells(out.getvalue().split("\n"))
    assert list(cells)[1:] == ["one", "two", "three", "Total"]
