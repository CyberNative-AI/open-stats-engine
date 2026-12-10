"""Grouped box statistics and exported marks, checked with invented rows."""

import io
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine"))

from ose import commands, missing as M  # noqa: E402,F401
from ose.commands.graph import _layout, _svg  # noqa: E402
from ose.dataset import Dataset, Variable  # noqa: E402
from ose.errors import StataError, Unsupported  # noqa: E402
from ose.interp import Interp  # noqa: E402


# Deliberately unsorted, with no label for the nonintegral level.
SAMPLES = {
    21: [8] * 8 + [9] * 4 + [10] * 8,
    2: [-5] * 12 + [-3] * 7 + [2],
    9.5: [3] * 4 + [5] * 4 + [6] * 4 + [7] * 4 + [10] * 3 + [15],
    -4: [-9, -9, -1, -1] + [0] * 4 + [1] * 4 + [2] * 4 + [3] * 3 + [11],
    6: [4] * 20,
}
LABELS = {-4: "Alder", 2: "Birch", 6: "Cedar", 21: "Elm"}
# order, label, Q1, median, Q3, lower and upper whisker, outlier observations
EXPECTED = [
    (-4, "Alder", 0, 1, 2, -1, 3, [-9, -9, 11]),
    (2, "Birch", -5, -5, -3, -5, -3, [2]),
    (6, "Cedar", 4, 4, 4, 4, 4, []),
    (9.5, "9.5", 5, 6, 7, 3, 10, [15]),
    (21, "Elm", 8, 9, 10, 8, 10, []),
]
BOX = 'graph box score, over(cohort) ytitle("Sample score")'
NS = {"svg": "http://www.w3.org/2000/svg"}


def session(tmp_path, samples=SAMPLES, extra=()):
    rows = [(value, code) for code, sample in samples.items() for value in reversed(sample)]
    y, g = np.array([*rows, *extra], dtype=float).T
    it = Interp(cwd=str(tmp_path), out=io.StringIO())
    it.ds = Dataset([Variable("score", "double", y), Variable("cohort", "double", g, vlabel="groups")],
                    value_labels={"groups": dict(LABELS)})
    return it


def test_five_group_statistics_and_bar_order(tmp_path):
    it = session(tmp_path)
    it.dispatch(BOX)
    assert it.graphs["Graph"] is it.graph
    assert it.transcript.getvalue() == ""
    assert it.graph["ylab"] == "Sample score"
    keys = ("code", "label", "q1", "median", "q3", "lower_whisker", "upper_whisker", "outliers")
    assert [tuple(group[key] for key in keys) for group in it.graph["groups"]] == EXPECTED
    levels = [group["code"] for group in it.graph["groups"]]
    it.dispatch("gen constant = 1")
    it.dispatch("twoway bar constant cohort")
    assert levels == list(it.graph["plots"][0]["x"])


def _points(node):
    return [tuple(map(float, pair.split(","))) for pair in node.get("points").split()]


def _line(node):
    return tuple(float(node.get(key)) for key in ("x1", "y1", "x2", "y2"))


def _check_geometry(root):
    # Independent screen coordinates for the five slots and the data range.
    centers = (84.8, 150.4, 216, 281.6, 347.2)
    labels = [(float(node.get("x")), node.text) for node in root.findall("svg:text", NS)
              if node.get("text-anchor") == "middle" and node.get("x")]
    assert labels == [(x, row[1]) for x, row in zip(centers, EXPECTED)], "group order"
    tick_labels = [node.text for node in root.findall("svg:text[@text-anchor='end']", NS)]
    assert tick_labels == ["-10", "0", "10"]

    fills = [_points(node) for node in root.findall("svg:polygon[@fill='#2f5d8a']", NS)]
    outlines = [_points(node) for node in root.findall("svg:polyline[@stroke='#000000']", NS)]
    whiskers = [_line(node) for node in root.findall("svg:line[@stroke='#2f5d8a']", NS)]
    medians = [_line(node) for node in root.findall("svg:line[@stroke='#ffffff']", NS)]
    rings = []
    for node in root.findall("svg:polyline[@stroke='#2f5d8a']", NS):
        path = _points(node)
        assert node.get("fill") == "none" and len(path) == 33 and path[0] == path[-1]
        xs, ys = zip(*path)
        rings.append((round((min(xs) + max(xs)) / 2, 2), round((min(ys) + max(ys)) / 2, 2)))
    assert (len(fills), len(outlines), len(whiskers), len(medians), len(rings)) == (5, 5, 8, 3, 4)

    screen_y = lambda value: round(248 - (value + 10.2) * 228 / 26.4, 2)
    for x, row in zip(centers, EXPECTED):
        label, q1, median, q3, lower, upper, outliers = row[1:]
        bottom, top = screen_y(q1), screen_y(q3)
        left, right = round(x - 18.368, 2), round(x + 18.368, 2)
        box = [(left, bottom), (right, bottom), (right, top), (left, top)]
        assert box in fills and box + box[:1] in outlines, f"{label}: box corners"
        for cap, edge in ((lower, q1), (upper, q3)):
            if cap != edge:
                cap_y = screen_y(cap)
                assert (x, screen_y(edge), x, cap_y) in whiskers, f"{label}: whisker stem"
                assert (round(x - 12.523636, 2), cap_y, round(x + 12.523636, 2), cap_y) in whiskers
        marks = [mark for mark in medians if round((mark[0] + mark[2]) / 2, 2) == x]
        if q1 < median < q3:
            assert len(marks) == 1 and top < marks[0][1] < bottom, f"{label}: median outside box"
            assert marks[0][1] == marks[0][3] == screen_y(median), f"{label}: median height"
        else:
            assert not marks, f"{label}: coincident median"
        assert sorted(y for rx, y in rings if rx == x) == sorted({screen_y(v) for v in outliers})


def test_export_geometry_detects_swapped_groups_and_outside_median(tmp_path):
    it = session(tmp_path)
    it.dispatch(BOX)
    it.dispatch("graph export five.svg")
    root = ET.parse(tmp_path / "five.svg").getroot()
    _check_geometry(root)

    first, second, *others = it.graph["groups"]
    swapped = dict(it.graph, groups=[second, first, *others])
    with pytest.raises(AssertionError, match="group order"):
        _check_geometry(ET.fromstring(_svg(_layout(swapped))))

    median = root.find("svg:line[@stroke='#ffffff']", NS)
    median.set("y1", "249")
    median.set("y2", "249")
    with pytest.raises(AssertionError, match="median outside box"):
        _check_geometry(root)


def test_subresolution_outliers_share_one_emitted_ring(tmp_path):
    it = session(tmp_path)
    it.dispatch(BOX)
    before = _svg(_layout(it.graph))
    samples = SAMPLES.copy()
    samples[-4] = [-9, -8.999999, *SAMPLES[-4][2:]]
    other = session(tmp_path, samples)
    other.dispatch(BOX)
    assert len(other.graph["groups"][0]["outliers"]) == 3
    assert _svg(_layout(other.graph)) == before


def test_disagreement_names_group_and_preserves_result(tmp_path):
    it = session(tmp_path, {6: [4] * 20, 21: [0, 1, 3, 6, 10, 12, 26]})
    it.dispatch("graph box score if cohort == 6, over(cohort)")
    previous = it.graph
    with pytest.raises(Unsupported, match=r"quartile rules disagree for group 21 \(Elm\)"):
        it.dispatch(BOX)
    assert it.graphs["Graph"] is it.graph is previous


def test_renamed_relabeled_single_group_if_in_and_missing(tmp_path):
    it = session(tmp_path, {21: [2], 6: [4] * 20}, [(500, M.EXT["z"]), (M.SYSMISS, 200), (900, 9)])
    it.dispatch("rename score measure")
    it.dispatch("rename cohort category")
    it.dispatch('label define names 6 "Renamed"')
    it.dispatch("label values category names")
    it.dispatch('label variable measure "Measured score"')
    it.dispatch("graph box measure if category != 21 in 1/23, over(category)")
    assert it.graph["ylab"] == "Measured score"
    assert [(group["code"], group["label"]) for group in it.graph["groups"]] == [(6, "Renamed")]
    svg = _svg(_layout(it.graph))
    assert b'>Renamed</text>' in svg
    assert b'>Measured score</text>' in svg


def test_singleton_and_empty_sample(tmp_path):
    it = session(tmp_path, {2: [-3]})
    it.dispatch(BOX)
    assert it.graph["groups"][0]["q1"] == it.graph["groups"][0]["q3"] == -3
    assert b'>Birch</text>' in _svg(_layout(it.graph))
    previous = it.graph
    with pytest.raises(StataError, match="no observations"):
        it.dispatch("graph box score if score > 0, over(cohort)")
    assert it.graphs["Graph"] is it.graph is previous


@pytest.mark.parametrize("bounds", [(1e-30, 2e-30), (-8.9e307, 8.9e307)])
def test_extreme_scales_export_finite_coordinates(tmp_path, bounds):
    it = session(tmp_path, {2: [bounds[0]], 6: [bounds[1]]})
    it.dispatch(BOX)
    root = ET.fromstring(_svg(_layout(it.graph)))
    grid = [_line(node) for node in root.findall("svg:line[@stroke='#dddddd']", NS)]
    assert len({line[1] for line in grid}) == len(grid) >= 3
    assert np.isfinite(grid).all()


@pytest.mark.parametrize(("command", "name"), [
    ("graph box score cohort, over(cohort)", "score cohort"),
    ("graph box score, over(cohort) by(cohort)", "by"),
    ("graph box score, over(cohort) over(score)", "over"),
    ("graph box score, over(cohort) over(cohort)", "over"),
    ("graph box score, over(cohort, sort(1))", "sort"),
    ("graph box score, over(cohort score)", "cohort score"),
    ("graph box score, over(cohort) horizontal", "horizontal"),
    ("graph box score, over(cohort) name(fig)", "name"),
    ("graph box score, over(cohort) ytitle(unquoted)", "ytitle"),
    ('graph box score, over(cohort) ytitle("one" "two")', "ytitle"),
    ("graph box score, ytitle(\"Sample\")", "over"),
    ("graph box score [fw=cohort], over(cohort)", "weights.*fw"),
    ("graph hbox score, over(cohort)", "hbox"),
])
def test_refuses_out_of_scope_syntax_by_name(tmp_path, command, name):
    it = session(tmp_path)
    with pytest.raises(Unsupported, match=name):
        it.dispatch(command)
    assert not getattr(it, "graphs", {})


@pytest.mark.parametrize(("extension", "signature"), [
    ("svg", b"<svg"), ("png", b"\x89PNG"), ("pdf", b"%PDF"), ("tif", b"II*\0"),
])
def test_existing_export_writers(tmp_path, extension, signature):
    it = session(tmp_path)
    it.dispatch(BOX)
    it.dispatch("graph copy snapshot")
    it.dispatch(f"graph export box.{extension}, name(snapshot)")
    assert (tmp_path / f"box.{extension}").read_bytes().startswith(signature)
