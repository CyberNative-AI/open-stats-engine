"""Invented category-chart data and geometry checked through command dispatch."""

import io
import shlex
import sys
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine"))

from ose import commands, missing as M  # noqa: E402,F401
from ose.commands import graph  # noqa: E402
from ose.dataset import Dataset, Variable  # noqa: E402
from ose.errors import Unsupported  # noqa: E402
from ose.interp import Interp  # noqa: E402

ROWS = ("2 -4 2", "1 2 9", "2 -2 6", "3 7 1", "1 6 3")


def load(it, columns, rows):
    names = columns.split()
    string_group = names[0].startswith("str")
    if string_group:
        names.pop(0)
    variables = []
    missing = {text: value for value, text in M.CODE_OF.items()}
    for index, (name, values) in enumerate(zip(names, zip(*(shlex.split(row) for row in rows)))):
        if string_group and index == 0:
            variables.append(Variable(name, "str6", np.asarray(values, dtype=object)))
        else:
            numbers = [missing[value] if value in missing else float(value) for value in values]
            variables.append(Variable(name, "double", np.asarray(numbers)))
    it.ds = Dataset(variables)


def fixture(rows=ROWS):
    it = Interp(out=io.StringIO())
    load(it, "zone revenue visits", rows)
    return it


def export(it, path, options=""):
    it.dispatch(f'graph export "{path}", {options}'.rstrip(", "))
    return path.read_bytes()


@pytest.mark.parametrize(("stat", "expected"), [
    ("mean", ((4, 6), (-3, 4), (7, 1))),
    ("sum", ((8, 12), (-6, 8), (7, 1))),
    ("count", ((2, 2), (2, 2), (1, 1))),
    ("min", ((2, 3), (-4, 2), (7, 1))),
    ("max", ((6, 9), (-2, 6), (7, 1))),
])
def test_statistic_cells(stat, expected):
    it = fixture()
    before = it.transcript.getvalue()
    it.dispatch(f"graph bar ({stat}) revenue visits, over(zone)")
    assert it.graph["cells"] == tuple(((i,), values) for i, values in enumerate(expected, 1))
    assert it.transcript.getvalue() == before


def test_asis_and_if_in():
    it = fixture()
    it.dispatch("graph hbar (asis) revenue visits if revenue != -2 in 1/4, over(zone)")
    assert it.graph["cells"] == (((1,), (2, 9)), ((2,), (-4, 2)), ((3,), (7, 1)))


def test_default_and_mixed_statistics_with_no_over():
    it = fixture()
    it.dispatch("graph dot revenue (sum) visits (count) revenue")
    assert it.graph["cells"] == (((), (1.8, 21, 5)),)


def test_sort_series_reverse_rows_and_swap(tmp_path):
    it = fixture()
    command = "graph dot revenue visits, over(zone, sort(1) descending)"
    it.dispatch(command)
    expected = (((3,), (7, 1)), ((1,), (4, 6)), ((2,), (-3, 4)))
    assert it.graph["cells"] == expected
    first = export(it, tmp_path / "first.svg")
    load(it, "zone revenue visits", reversed(ROWS))
    it.dispatch(command)
    assert export(it, tmp_path / "reverse.svg") == first
    # Keep the sorting statistic attached to the same outcome after swapping.
    it.dispatch("graph dot visits revenue, over(zone, sort(2) descending)")
    assert it.graph["cells"] == tuple((key, values[::-1]) for key, values in expected)
    assert export(it, tmp_path / "swap.svg") != first


def test_sort_variable_and_nested_order():
    it = Interp(out=io.StringIO())
    load(it, 'str5 outer inner measure rank', ('"b" 2 4 5', '"a" 2 8 7', '"b" 1 2 5', '"a" 1 1 7'))
    it.dispatch("graph hbar (max) measure, over(outer, sort(rank))")
    assert it.graph["cells"] == ((("b",), (4,)), (("a",), (8,)))
    it.dispatch("graph hbar (asis) measure, over(outer) over(inner, descending)")
    assert it.graph["cells"] == ((("a", 2), (8,)), (("a", 1), (1,)), (("b", 2), (4,)), (("b", 1), (2,)))
    kept = it.graph
    # With two over() the outer statistic and the inner order each have two readings.
    for command in ("graph hbar measure, over(outer, sort(rank)) over(inner)",
                    "graph hbar measure, over(outer) over(inner, sort(1))",
                    "graph dot measure, over(outer, sort(1) descending) over(inner)"):
        with pytest.raises(Unsupported, match=r"sort\(\) with two over"):
            it.dispatch(command)
        assert it.graph is kept


def test_numeric_value_labels_and_relabels_do_not_sort_the_data(tmp_path):
    it = fixture()
    it.dispatch('label define zoning 1 "West" 2 "East" 3 "North"')
    it.dispatch("label values zone zoning")
    it.dispatch("rename zone district")
    it.dispatch("rename revenue balance")
    it.dispatch('graph dot balance visits, over(district, sort(1) descending label(angle(vertical)) relabel(1 "Bay"))')
    assert it.graph["labels"] == (("North",), ("Bay",), ("East",))
    svg = export(it, tmp_path / "labels.svg")
    assert all(label in svg for label in (b"North", b"Bay", b"East"))
    assert b"West" not in svg


def test_missing_readings_disagree_then_agree_and_group_missing_is_dropped():
    it = Interp(out=io.StringIO())
    load(it, "g a b", ("1 4 8", "1 6 .a", ". 25 80", "2 3 1"))
    it.dispatch("graph bar a, over(g) name(prior)")
    prior = it.graph
    with pytest.raises(Unsupported, match=r"missing-value readings disagree in cell \(1[^)]*\).*a"):
        it.dispatch("graph dot a b, over(g) name(prior)")
    assert it.graph is prior and it.graphs == {"Graph": prior, "prior": prior}
    it.dispatch("replace a = 4 if g == 1")
    it.dispatch("graph dot a b, over(g)")
    assert it.graph["cells"] == (((1,), (4, 8)), ((2,), (3, 1)))
    with pytest.raises(Unsupported, match="missing-value readings disagree"):
        it.dispatch("graph hbar (count) a b, over(g)")


def test_missing_string_level_and_shared_empty_cell():
    it = Interp(out=io.StringIO())
    load(it, 'str5 g a b', ('"fresh" 4 8', '"dry" . .', '"" 25 80'))
    it.dispatch("graph dot a b, over(g)")
    assert it.graph["cells"] == ((("dry",), (None, None)), (("fresh",), (4, 8)))
    assert len([shape for shape in graph._layout(it.graph) if shape[0] == "dot"]) == 2


@pytest.mark.parametrize(("command", "reason"), [
    ("graph bar (percent) revenue, over(zone)", "percent"),
    ("graph bar (rawsum) revenue, over(zone)", "rawsum"),
    ("graph dot (median) revenue, over(zone)", "median"),
    ("graph dot (p25) revenue, over(zone)", "p25"),
    ("graph dot (asis) revenue, over(zone)", "asis.*one row"),
    ("graph dot (count) revenue, over(zone, sort(1))", "sort.*tie"),
    ("graph dot revenue, over(zone, sort(visits))", "sort.*constant"),
    ("graph dot revenue, over(zone, sort(2))", "sort.*out of range"),
    ("graph dot revenue, over(zone, missing)", "missing"),
    ("graph dot revenue, over(zone, relabel(1))", "relabel"),
    ("graph hbar revenue, over(zone) over(visits) over(revenue)", "more than two over"),
    ("graph bar revenue, over(zone) stack", "stack"),
    ("graph hbar revenue, over(zone) asyvars", "asyvars"),
    ("graph dot revenue, over(zone) percentages", "percentages"),
    ("graph bar revenue, over(zone) by(visits)", "by"),
    ("graph bar revenue, over(zone) blabel(bar)", "blabel"),
    ("graph bar revenue [aw=visits], over(zone)", "weights.*aw"),
    ("graph bar revenue, over(zone) yscale(log)", "yscale.*log"),
    ("graph hbar revenue, over(zone) custom(unsettled)", "custom"),
])
def test_refuses_by_name(command, reason):
    it = fixture()
    with pytest.raises(Unsupported, match=reason):
        it.dispatch(command)
    assert getattr(it, "graph", None) is None


@pytest.mark.parametrize("count", [1, 25])
@pytest.mark.parametrize("kind", ["bar", "hbar", "dot"])
def test_group_count_and_svg_geometry(tmp_path, count, kind):
    it = Interp(out=io.StringIO())
    load(it, "str6 g a b", (f'"G{i:02d}" {-i} {i}' for i in range(1, count + 1)))
    it.dispatch(f'graph {kind} (asis) a b, over(g) title("A chart") ytitle("Amount")')
    svg = ElementTree.fromstring(export(it, tmp_path / "chart.svg"))
    ns = {"s": "http://www.w3.org/2000/svg"}
    marks = svg.findall("s:circle" if kind == "dot" else "s:rect", ns)
    assert len(marks) == count * 2
    texts = {node.text: node for node in svg.findall("s:text", ns)}
    assert len([label for label in texts if label and label.startswith("G")]) == count
    assert {"A chart", "Amount", "0"} <= texts.keys()
    neg, pos = marks[:2]
    if kind == "dot":
        assert neg.get("cy") == pos.get("cy")
        assert float(neg.get("cx")) < float(texts["0"].get("x")) < float(pos.get("cx"))
    elif kind == "hbar":
        assert float(neg.get("x")) < float(texts["0"].get("x")) == float(pos.get("x"))
        assert float(neg.get("x")) + float(neg.get("width")) == pytest.approx(float(pos.get("x")), abs=0.02)
    else:
        assert float(neg.get("y")) == pytest.approx(float(pos.get("y")) + float(pos.get("height")), abs=0.02)


def test_writers_save_copy_and_combine(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    it = fixture()
    it.dispatch('graph dot revenue visits, over(zone) marker(1, msymbol(o)) marker(2, mcolor(red)) '
                'bar(1, color(blue)) legend(off) yline(0) ytitle("Level") name(saved, replace)')
    assert it.graph is it.graphs["saved"] is it.graphs["Graph"]
    for suffix, magic in (("pdf", b"%PDF-"), ("svg", b"<svg"), ("eps", b"%!PS"),
                          ("png", b"\x89PNG"), ("tif", b"II*\0")):
        options = 'replace fontface("Courier New") as(pdf)' if suffix == "pdf" else ""
        assert export(it, tmp_path / f"chart.{suffix}", options).startswith(magic)
    it.dispatch("graph copy saved snapshot")
    it.dispatch('graph save "saved.gph"')
    it.dispatch("graph bar visits, over(zone)")
    assert export(it, tmp_path / "snapshot.svg", "name(snapshot)") == (tmp_path / "chart.svg").read_bytes()
    it.dispatch('graph combine Graph "saved.gph", name(panels)')
    assert export(it, tmp_path / "panels.svg", "name(panels)").count(b"<circle") == 6
