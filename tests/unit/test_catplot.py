"""The grouped-percent panel contract, exercised without graph integration."""
from copy import deepcopy
import io
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "engine"))

from ose.commands import catplot, graph  # noqa: E402
from ose.dataset import Dataset, Variable  # noqa: E402
from ose.errors import StataError, Unsupported  # noqa: E402
from ose.interp import Interp  # noqa: E402
from ose.missing import SYSMISS  # noqa: E402


BASE = "recast(bar) percent(arm) asyvar"
STYLES = (
    'bar(1, color(black) fintensity(inten80)) bar(2, color(gray) fintensity(inten80)) '
    'ytitle("") ylabel(0(25)100, labcolor(gray)) yscale(range(0 100.1) lc(gray)) '
    'var1opts(label(labsize(small) labcolor(gray)) relabel(2 "Treatment" 1 "Control")) '
    'var2opts(relabel(3 "DK/skip" 1 "Oppose" 2 "Support") label(labsize(small) labcolor(gray))) '
    'plotregion(margin(0 0 0 0)) graphregion(margin(1 2 1 2)) '
    'legend(cols(2)) scheme(plotplainblind)'
)


@pytest.fixture
def session():
    # The contract's 19 rows, entered in reverse. The recode makes missing a category.
    rows = []
    for panel, arm, counts in [(20, 0, (1, 3, 0)), (20, 1, (2, 1, 2)),
                               (10, 0, (1, 1, 1)), (10, 1, (0, 2, 5))]:
        for support, n in zip((0, 1, SYSMISS), counts):
            rows.extend([(panel, arm, support)] * n)
    assert len(rows) == 19
    topic, arm, support = np.array(rows[::-1]).T
    it = Interp(out=io.StringIO())
    it.ds = Dataset([Variable("topic", "byte", topic), Variable("arm", "byte", arm),
                     Variable("raw_support", "double", support),
                     Variable("response", "byte", np.where(support == SYSMISS, 2, support)),
                     Variable("text", "str1", np.array(["a"] * len(rows), dtype=object))])
    return it


def draw_panel(it, topic):
    catplot.cmd_catplot(it, f'arm response if topic == {topic}, {BASE} {STYLES} title("Topic {topic}")')
    return it.graph


def _texts(shapes):
    return [s for s in shapes if s[0] == "text"]


def test_grouped_percent_geometry_with_reversed_input_and_panel_order(session):
    panels = [draw_panel(session, topic) for topic in (20, 10)]
    assert session.transcript.getvalue() == ""
    assert session.graphs["Graph"] is panels[1]
    assert [g["title"] for g in panels] == ["Topic 20", "Topic 10"]

    expected = [
        [[25, 40], [75, 20], [0, 40]],
        [[100 / 3, 0], [100 / 3, 200 / 7], [100 / 3, 500 / 7]],
    ]
    for g, heights in zip(panels, expected):
        shapes = catplot.layout(g, show_legend=False)
        assert np.array(g["bars"]) == pytest.approx(np.array(heights))
        assert [t[3] for t in _texts(shapes)] == [
            "0", "25", "50", "75", "100", "Oppose", "Support", "DK/skip", g["title"]
        ]
        category = {t[3]: t[1] for t in _texts(shapes) if t[3] in ("Oppose", "Support", "DK/skip")}
        ticks = {t[3]: t[2] for t in _texts(shapes) if t[3] in ("0", "100")}
        points_per_percent = (ticks["100"] - ticks["0"]) / 100
        bars = [s for s in shapes if s[0] == "rect"]
        assert all(bar[4] > 0 for bar in bars)
        zero_line = next(s for s in reversed(shapes) if s[0] == "line")
        assert zero_line[2] == zero_line[4]
        assert all(bar[2] == pytest.approx(zero_line[2]) for bar in bars)
        width = bars[0][3]
        for center, group in zip(category.values(), heights):
            for arm, height in enumerate(group):
                slot_x = center + (arm - 1) * width
                slot = [bar for bar in bars if bar[1] == pytest.approx(slot_x)]
                if height == 0:
                    assert slot == []
                else:
                    assert len(slot) == 1
                    assert slot[0][4] / points_per_percent == pytest.approx(height)
                    assert slot[0][5] == ("#333333", "#999999")[arm]
        assert len(bars) == 5
        assert [key["label"] for key in g["legend"]["keys"]] == ["Control", "Treatment"]


def test_round_trip_can_redraw_with_or_without_legend(session):
    g = draw_panel(session, 20)
    payload = json.dumps(g, allow_nan=False)
    recovered = catplot.read_state(json.loads(payload))
    with_legend = catplot.layout(recovered)
    without_legend = catplot.layout(recovered, show_legend=False)
    assert with_legend == catplot.layout(g)
    assert without_legend == catplot.layout(g, show_legend=False)
    assert with_legend == catplot.layout(recovered, show_legend=True)
    legend_shapes, height = catplot.legend_layout(recovered["legend"], graph.W_PT)
    assert with_legend[-len(legend_shapes):] == legend_shapes
    assert [t[3] for t in _texts(legend_shapes)] == ["Control", "Treatment"]
    assert len([s for s in with_legend if s[0] == "rect"]) == 7
    assert len([s for s in without_legend if s[0] == "rect"]) == 5
    assert not {"Control", "Treatment"} & {t[3] for t in _texts(without_legend)}
    categories = {"Oppose", "Support", "DK/skip"}
    for before, after in zip([s for s in _texts(with_legend) if s[3] in categories],
                             [s for s in _texts(without_legend) if s[3] in categories]):
        assert before[2] - after[2] == pytest.approx(height)
    assert json.dumps(recovered, allow_nan=False) == payload
    assert recovered["axis"]["label_color"] == recovered["label_style"]["color"] == "#808080"


def test_shared_legend_band_centers_each_row_and_reserves_its_height(session):
    g = draw_panel(session, 20)
    legend = g["legend"]
    shapes, height = catplot.legend_layout(legend, 200)
    smaller, smaller_height = catplot.legend_layout(legend, 200, labsize="vsmall")
    assert all(a[5] > b[5] for a, b in zip(_texts(shapes), _texts(smaller)))
    assert [s[3:5] for s in shapes if s[0] == "rect"] == [s[3:5] for s in smaller if s[0] == "rect"]
    assert smaller_height <= height

    single_column = {**legend, "cols": 1}
    two_rows, taller = catplot.legend_layout(single_column, 200)
    assert taller > height
    assert _texts(two_rows)[0][2] > _texts(two_rows)[1][2]
    narrow, narrow_height = catplot.legend_layout(legend, 36, labsize="vsmall")
    for row, band, width in [(shapes, height, 200), (smaller, smaller_height, 200),
                             (two_rows[:2], taller, 200), (two_rows[2:], taller, 200),
                             (narrow, narrow_height, 36)]:
        last_label = _texts(row)[-1]
        end = last_label[1] + len(last_label[3]) * last_label[5] / 2
        assert row[0][1] == pytest.approx(width - end)
        assert 0 <= row[0][1] < end <= width
        for shape in row:
            assert 0 <= shape[2] <= band
            if shape[0] == "rect":
                assert shape[2] + shape[4] <= band
            else:
                assert 0 <= shape[2] - shape[5] / 4
                assert shape[2] + shape[5] <= band


def test_numeric_missing_rows_are_excluded_from_either_variable(session):
    session.ds.var("arm").data[-1] = SYSMISS
    catplot.cmd_catplot(session, f"arm raw_support if topic == 20, {BASE}")
    assert session.graph["labels"] == ["0", "1"]
    assert np.array(session.graph["bars"]) == pytest.approx(np.array([[0, 200 / 3], [100, 100 / 3]]))
    with pytest.raises(StataError, match="no observations") as error:
        catplot.cmd_catplot(session, f"arm raw_support if topic == 99, {BASE}")
    assert error.value.rc == 2000


@pytest.mark.parametrize("main,options", [
    ("arm response", "recast(bar) percent asyvar"),
    ("arm response", "recast(bar) percent(response) asyvar"),
    ("arm response", "recast(bar) percent(arm)"),
    ("arm response", "recast(dot) percent(arm) asyvar"),
    ("text response", "recast(bar) percent(text) asyvar"),
    ("arm text", BASE),
    ("arm response in 1/2", BASE),
    ("arm response [fw=topic]", BASE),
    ("arm response [aw=topic]", BASE),
    ("arm response [pw=topic]", BASE),
    ("arm response [iw=topic]", BASE),
    ("arm response", BASE + " by(topic)"),
    ("arm response", BASE + " over(response)"),
    ("arm response", BASE + " recast(bar)"),
    ("arm response", BASE + " bar(1, color(black)) bar(1, color(gray))"),
    ("arm response", BASE + " bar(3, color(black))"),
    ("arm response", BASE + " bar(1, color(red))"),
    ("arm response", BASE + " bar(1, fintensity(inten20))"),
    ("arm response", BASE + " var1opts(label(labsize(vsmall)))"),
    ("arm response", BASE + ' var2opts(relabel(1 "a" 1 "b"))'),
    ("arm response", BASE + ' title("a", size(small))'),
    ("arm response", BASE + ' ytitle("Percent")'),
    ("arm response", BASE + " yscale(range(100 0))"),
    ("arm response", BASE + " ylabel(0(0)100)"),
    ("arm response", BASE + " ylabel(0(.00001)100)"),
    ("arm response", BASE + " plotregion(margin(0 0 NaN 0))"),
    ("arm response", BASE + " legend(cols(0))"),
    ("arm response", BASE + " legend(off)"),
    ("arm response", BASE + " scheme(s2color)"),
])
def test_unwitnessed_command_options_and_weights_refuse_without_replacing_graph(session, main, options):
    original = draw_panel(session, 20)
    with pytest.raises(Unsupported):
        catplot.cmd_catplot(session, f"{main}, {options}")
    assert session.graph is original
    assert session.graphs["Graph"] is original


@pytest.mark.parametrize("path,bad", [
    (("kind",), "vioplot"),
    (("scheme",), "s2color"),
    (("title",), "invalid\x00title"),
    (("title",), "x" * (graph.GPH_DRAW_LIMIT + 1)),
    (("labels",), []),
    (("bars",), [[0, 100]] * graph.GPH_DRAW_LIMIT),
    (("bars", 0), [100]),
    (("bars", 0, 0), float("nan")),
    (("bars", 0, 0), True),
    (("bars", 0, 0), -1),
    (("bars", 0, 0), 101),
    (("bars", 0, 0), 10 ** 500),
    (("axis", "ticks"), [0, 25, 25, 100]),
    (("axis", "ticks"), [0, 1000]),
    (("axis", "range"), [0, float("inf")]),
    (("axis", "range"), [1, 100]),
    (("margins",), [0, 0, graph.H_PT, 0]),
    (("legend", "cols"), graph.GPH_DRAW_LIMIT + 1),
    (("legend", "cols"), True),
    (("legend", "keys"), []),
    (("legend", "keys", 0, "fill"), "rgb(0,0,0)"),
    (("legend", "keys", 0, "label"), " "),
    (("legend", "keys", 0, "label"), []),
    (("legend", "keys", 0, "extra"), True),
])
def test_malformed_saved_metadata_refuses(session, path, bad):
    g = deepcopy(draw_panel(session, 20))
    item = g
    for key in path[:-1]:
        item = item[key]
    item[path[-1]] = bad
    with pytest.raises(ValueError):
        catplot.read_state(g)


def test_saved_metadata_checks_total_work_and_required_fields(session):
    g = draw_panel(session, 20)
    g["labels"] = ["x" * (graph.GPH_DRAW_LIMIT // 2)] * len(g["bars"])
    with pytest.raises(ValueError, match="drawing limit"):
        catplot.read_state(g)
    g = draw_panel(session, 20)
    del g["legend"]
    with pytest.raises(ValueError):
        catplot.read_state(g)
