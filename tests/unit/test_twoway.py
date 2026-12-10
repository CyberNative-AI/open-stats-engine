"""twoway plots and graph export (invented data). The plotted values are read back from the layout's coordinates
through the axis inverse, not from pixels, so a bar at the wrong x or height fails."""
import io
import os
import struct
import sys
import zlib
from xml.etree import ElementTree

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "engine"))

from ose import commands  # noqa: F401
from ose.commands import graph as G
from ose.errors import StataError, Unsupported
from ose.interp import Interp
from ose.web import run_with_figures, run_with_outputs


def session(tmp_path, lines=()):
    it = Interp(cwd=str(tmp_path), out=io.StringIO())
    for ln in ("clear", "set obs 8", "gen double x = _n", "gen double y = x^2 / 10", "gen double lo = y - 1", "gen double hi = y + 1", *lines):
        it.exec_line(ln)
    it.transcript = io.StringIO()
    return it


def plotted(it):
    """{plot index: [(kind, data tuple)]} read back from the shapes' pixel-space coordinates."""
    g = it.graph
    shapes = G._layout(g)
    v = g["view"]
    out = {}
    for s in shapes:
        tag = s[-1] if s[0] in ("rect", "line", "poly", "fill", "dot") else None
        if not tag:
            continue
        pi = tag[1]
        if s[0] == "rect":
            x0, y0, w, h = s[1:5]
            out.setdefault(pi, []).append(("bar", ((v["xinv"](x0) + v["xinv"](x0 + w)) / 2, v["yinv"](y0 + h), v["yinv"](y0))))
        elif s[0] == "dot":
            out.setdefault(pi, []).append(("dot", (v["xinv"](s[1]), v["yinv"](s[2]))))
        elif s[0] == "poly":
            out.setdefault(pi, []).append(("poly", [(v["xinv"](a), v["yinv"](b)) for a, b in s[1]]))
        elif s[0] == "fill":
            out.setdefault(pi, []).append(("fill", [(v["xinv"](a), v["yinv"](b)) for a, b in s[1]]))
        elif s[0] == "line":
            out.setdefault(pi, []).append(("seg", (v["xinv"](s[1]), v["yinv"](s[2]), v["xinv"](s[3]), v["yinv"](s[4]))))
    return out


def near(a, b, tol=1e-9):
    return abs(a - b) <= tol * max(1.0, abs(b))


# --- values -----------------------------------------------------------------------

def test_graph_set_ps_logo_off_is_silent(tmp_path):
    it = session(tmp_path)
    it.exec_line("graph set ps logo off")
    assert it.transcript.getvalue() == ""
    with pytest.raises(Unsupported, match="graph set"):
        it.exec_line("graph set ps logo on")


def test_bar_rcap_scatter_values(tmp_path):
    it = session(tmp_path)
    it.exec_line("twoway (bar y x, barwidth(0.5)) (rcap hi lo x) (scatter y x)")
    pl = plotted(it)
    bars = [d for k, d in pl[0] if k == "bar"]
    assert len(bars) == 8
    for (cx, top, base), i in zip(sorted(bars), range(1, 9)):
        assert near(cx, i) and near(top, i * i / 10) and near(base, 0.0)
    caps = [d for k, d in pl[1] if k == "seg"]
    assert len(caps) == 24                       # one stem and two caps per row
    stems = sorted(d for d in caps if near(d[0], d[2]))
    assert len(stems) == 8
    for (x0, y0, x1, y1), i in zip(stems, range(1, 9)):      # the first y variable (hi) is the stem's first end
        assert near(x0, i) and near(y0, i * i / 10 + 1) and near(y1, i * i / 10 - 1)
    dots = sorted(d for k, d in pl[2] if k == "dot")
    assert [round(a, 9) for a, _ in dots] == list(range(1, 9))
    assert all(near(b, a * a / 10) for a, b in dots)


def test_if_in_missing_and_overall_qualifier(tmp_path):
    it = session(tmp_path, ["replace y = . in 3"])
    it.exec_line("twoway (scatter y x if x > 1) (scatter y x in 1/5) if x != 5")
    pl = plotted(it)
    assert sorted(round(a) for _, (a, _) in pl[0]) == [2, 4, 6, 7, 8]     # y missing at 3, x==5 left out, x>1
    assert sorted(round(a) for _, (a, _) in pl[1]) == [1, 2, 4]           # in 1/5, missing y at 3, x==5 left out


def test_grouped_scatter_uses_union_of_plotted_rows_and_shares_axes(tmp_path):
    it = session(tmp_path, [
        "gen g = cond(mod(x, 2), 7, 2)",
        "replace g = . in 8",
        "replace y = 500 in 8",
        "replace y = 50 in 7",
        'label define labs 2 "West Ridge" 7 "East Bank"',
        "label values g labs",
    ])
    it.exec_line('twoway (scatter y x if x < 8) (line y x if x < 7) if x > 1, by(g, rows(1))')
    west, east = it.graph["children"]
    assert [west["title"], east["title"]] == ["West Ridge", "East Bank"]
    assert west["plots"][0]["series"][0]["x"].tolist() == [2, 4, 6]
    assert east["plots"][0]["series"][0]["x"].tolist() == [3, 5, 7]
    assert east["plots"][1]["series"][0]["segs"][0][0].tolist() == [3, 5]
    assert west["view"]["fx"](7) == east["view"]["fx"](7)
    assert west["view"]["fy"](50) == east["view"]["fy"](50)
    assert east["view"]["fy"](50) < G.H_PT


@pytest.mark.parametrize("form", [
    "by(g)", "by(g, r(2))", "by(g x, r(1))", "by(g, r(1) yrescale)",
    "by(g, r(1) xrescale)", "by(g, r(1) total)", "by(g, r(1) legend(on))",
    'by(g, r(1) note("custom"))', 'by(g, r(1)) subtitle("custom")',
    "by(g, r(1)) xscale(log)", "by(g, r(1)) yscale(reverse)",
    "by(string_group, r(1))", "by(missing_group, r(1))"
])
def test_unwitnessed_by_forms_refuse(tmp_path, form):
    it = session(tmp_path, [
        "gen g = 1",
        'gen string_group = "group"',
        "gen missing_group = .",
    ])
    with pytest.raises(Unsupported, match=r"twoway by\(\)"):
        it.exec_line(f"twoway (scatter y x), {form}")
    assert getattr(it, "graph", None) is None


def test_marker_labels_follow_the_filtered_observations(tmp_path):
    it = session(tmp_path, [
        'gen label = ""',
        'replace label = "  Oak" in 1',
        'replace label = "Missing point" in 2',
        'replace label = "(Pine)" in 4',
        'replace label = "Filtered" in 5',
        'replace y = . in 2',
        'gen order = -x',
    ])
    it.exec_line("sort order")
    it.exec_line("twoway (scatter y x if x < 5, mla(label) ms(none) mlabposition(3) "
                 "mlabsize(medsmall) mlabcolor(black)) (scatter y x in 1)")
    g = it.graph
    shapes = G._layout(g)
    labels = [s for s in shapes if s[0] == "text" and s[3] in ("Oak", "(Pine)")]
    assert [s[3] for s in labels] == ["(Pine)", "Oak"]
    for shape, x in zip(labels, (4, 1)):
        _, left, baseline, _, anchor, size = shape
        assert (anchor, size) == ("l", 7)
        assert near(g["view"]["xinv"](left - 0.55 * size), x)
        assert near(g["view"]["yinv"](baseline + 0.35 * size), x * x / 10)
    text = {s[3] for s in shapes if s[0] == "text"}
    assert not {"Missing point", "Filtered"} & text
    assert [round(g["view"]["xinv"](s[1])) for s in shapes if s[0] == "dot"] == [8]


def test_bar_identical_repeats_are_one_bar_differing_repeats_refuse(tmp_path):
    it = session(tmp_path, ["set obs 24", "replace x = mod(_n - 1, 8) + 1", "replace y = x^2 / 10"])
    it.exec_line("twoway bar y x")                 # three identical rows per x
    assert len([1 for k, _ in plotted(it)[0] if k == "bar"]) == 8
    it.exec_line("replace y = y + 1 in 1")         # row 1 differs from the other two rows at x == 1
    with pytest.raises(Unsupported, match="several different bars at x=1"):
        it.exec_line("twoway bar y x")


def test_rcap_repeated_rows_drawn_once(tmp_path):
    it = session(tmp_path, ["set obs 32", "replace x = mod(_n - 1, 8) + 1", "replace y = x^2 / 10", "replace lo = y - 1", "replace hi = y + 1"])
    it.exec_line("twoway rcap hi lo x")
    stems = [d for k, d in plotted(it)[0] if k == "seg" and near(d[0], d[2])]
    assert len(stems) == 8


def test_bars_of_two_plots_share_one_width_unit(tmp_path):
    it = session(tmp_path, ["gen a = y if inlist(x, 1, 5)", "gen b = y if inlist(x, 2, 6)"])
    it.exec_line("twoway (bar a x) (bar b x)")
    g = it.graph
    shapes = [s for s in G._layout(g) if s[0] == "rect"]
    widths = {round(s[3], 6) for s in shapes}
    assert len(shapes) == 4 and len(widths) == 1
    v = g["view"]
    assert near(v["xinv"](shapes[0][1] + shapes[0][3]) - v["xinv"](shapes[0][1]), 1.0, 1e-6)   # one x unit by default


def test_default_bar_width_is_one_x_unit_whatever_the_spacing(tmp_path):
    it = session(tmp_path, ["replace x = 2 * x"])
    it.exec_line("twoway bar y x")
    g = it.graph
    shapes = [s for s in G._layout(g) if s[0] == "rect"]
    v = g["view"]
    assert shapes and all(near(v["xinv"](s[1] + s[3]) - v["xinv"](s[1]), 1.0, 1e-6) for s in shapes)
    it.exec_line("twoway bar y x, barwidth(0.5)")
    shapes = [s for s in G._layout(it.graph) if s[0] == "rect"]
    v = it.graph["view"]
    assert all(near(v["xinv"](s[1] + s[3]) - v["xinv"](s[1]), 0.5, 1e-6) for s in shapes)


def test_bar_color_uses_witnessed_fills_and_preserves_legend_order(tmp_path):
    it = session(tmp_path)
    it.exec_line(
        "twoway (bar y x in 1, col(red*1.2)) (rcap hi lo x in 1, color(blue*1.2)) "
        "(bar y x in 2, color(red*0.8)) (bar y x in 3, color(blue*0.8)) "
        "(bar y x in 4, color(blue*1.2)) (bar y x in 5, color(sand)), "
        'legend(order(5 "Fourth" 1 "First"))'
    )
    shapes = G._layout(it.graph)
    bars = [shape for shape in shapes if shape[0] == "rect" and shape[-1]]
    assert [shape[-1][2] for shape in bars] == [1, 2, 3, 4, 5]
    assert [shape[5] for shape in bars] == ["#dd3333", "#ff5c5c", "#5c5cff", "#3333dd", "#555555"]
    assert [shape[5] for shape in shapes if shape[0] == "rect" and shape[-1] is None] == ["#3333dd", "#dd3333"]
    assert [shape[5] for shape in shapes if shape[0] == "line" and shape[-1]] == ["#222222"] * 3


def test_bar_base_and_negative_values(tmp_path):
    it = session(tmp_path, ["replace y = -y in 2"])
    it.exec_line("twoway bar y x, base(1)")
    bars = {round(c): (top, base) for k, (c, top, base) in plotted(it)[0]}
    assert near(bars[2][0], 1.0) and near(bars[2][1], -0.4)   # drawn between base and value, either way up
    assert near(bars[3][0], 1.0) and near(bars[3][1], 0.9)


def test_line_breaks_at_missing_unless_cmissing_n(tmp_path):
    it = session(tmp_path, ["replace y = . in 4"])
    it.exec_line("twoway line y x")
    segs = [[round(a) for a, _ in d] for k, d in plotted(it)[0] if k == "poly"]
    assert segs == [[1, 2, 3], [5, 6, 7, 8]]
    it.exec_line("twoway line y x, cmissing(n)")
    segs = [[round(a) for a, _ in d] for k, d in plotted(it)[0] if k == "poly"]
    assert segs == [[1, 2, 3, 5, 6, 7, 8]]


def test_line_follows_data_order_sort_orders_by_x(tmp_path):
    it = session(tmp_path, ["gen k = 9 - x", "gen yy = y in 1/8"])
    it.exec_line("twoway line y k")
    xs = [a for k, d in plotted(it)[0] if k == "poly" for a, _ in d]
    assert [round(a) for a in xs] == [8, 7, 6, 5, 4, 3, 2, 1]
    it.exec_line("twoway line y k, sort")
    xs = [a for k, d in plotted(it)[0] if k == "poly" for a, _ in d]
    assert [round(a) for a in xs] == [1, 2, 3, 4, 5, 6, 7, 8]


def test_connected_has_points_and_line(tmp_path):
    it = session(tmp_path)
    it.exec_line("twoway connected y x")
    kinds = [k for k, _ in plotted(it)[0]]
    assert kinds.count("poly") == 1 and kinds.count("dot") == 8


def test_sort_with_tied_x_and_different_y_refuses(tmp_path):
    it = session(tmp_path, ["replace x = 1 in 2"])
    with pytest.raises(Unsupported, match="sort with several different values at x=1"):
        it.exec_line("twoway line y x, sort")
    it.exec_line("twoway line y x")        # without sort the data order settles it
    assert len(plotted(it)[0]) == 1


def test_rarea_polygon_is_upper_edge_then_lower_edge_back(tmp_path):
    it = session(tmp_path)
    it.exec_line("twoway rarea hi lo x")
    (kind, pts), = plotted(it)[0]
    assert kind == "fill" and len(pts) == 16
    assert all(near(a, i + 1) and near(b, (i + 1) ** 2 / 10 + 1) for i, (a, b) in enumerate(pts[:8]))
    assert all(near(a, 8 - i) and near(b, (8 - i) ** 2 / 10 - 1) for i, (a, b) in enumerate(pts[8:]))


def test_several_y_variables_make_several_series(tmp_path):
    it = session(tmp_path)
    it.exec_line("twoway scatter y lo hi x")
    assert len(plotted(it)) == 1 and len([1 for k, _ in plotted(it)[0] if k == "dot"]) == 24


def test_both_forms_and_abbreviations_draw_the_same(tmp_path):
    it = session(tmp_path)
    refs = []
    for cmd in ("twoway (bar y x) (rcap hi lo x)", "tw bar y x || rcap hi lo x", "graph twoway bar y x || rcap hi lo x",
                "graph tw (bar y x) (rcap hi lo x)", "twoway (bar y x) || (rcap hi lo x)"):
        it.exec_line(cmd)
        refs.append(plotted(it))
    assert all(r == refs[0] for r in refs)


def test_log_and_reverse_scales_are_honoured(tmp_path):
    it = session(tmp_path, ["gen lx = 10^x"])
    it.exec_line("twoway scatter y lx, xscale(log)")
    xs = sorted(a for _, (a, _) in plotted(it)[0])
    assert all(near(a, 10.0 ** (i + 1), 1e-9) for i, a in enumerate(xs))
    shapes = G._layout(it.graph)
    px = sorted(s[1] for s in shapes if s[0] == "dot")
    gaps = [b - a for a, b in zip(px, px[1:])]
    assert max(gaps) - min(gaps) < 1e-6               # equal spacing on a log axis
    it.exec_line("twoway scatter y x, xscale(reverse)")
    dots = sorted((s[1], s[2]) for s in G._layout(it.graph) if s[0] == "dot")
    assert near(it.graph["view"]["xinv"](dots[0][0]), 8) and near(it.graph["view"]["xinv"](dots[-1][0]), 1)


def test_log_scale_refuses_nonpositive(tmp_path):
    it = session(tmp_path, ["replace y = 0 in 1"])
    with pytest.raises(Unsupported, match="yscale\\(log\\) with values <= 0"):
        it.exec_line("twoway scatter y x, yscale(log)")
    with pytest.raises(Unsupported, match="bar with a log y scale"):
        it.exec_line("twoway bar x y, yscale(log)")


def test_range_expands_the_axis(tmp_path):
    it = session(tmp_path)
    it.exec_line("twoway scatter y x, yscale(range(-20 40))")
    v = it.graph["view"]
    G._layout(it.graph)
    assert v["yinv"](G.B) < -20 and v["yinv"](G.H_PT - G.T) > 40
    it = session(tmp_path)
    it.exec_line("twoway scatter y x")
    G._layout(it.graph)
    assert it.graph["view"]["yinv"](G.B) > -2


def _y_extent(tmp_path, opts):
    it = session(tmp_path)
    it.exec_line("twoway line y x, sort " + opts)
    G._layout(it.graph)
    v = it.graph["view"]
    return v["yinv"](G.B), v["yinv"](G.H_PT - G.T), plotted(it)


def test_range_numlist_steps_and_spaces_widen_like_the_two_ends(tmp_path):
    """`range(-5 (5) 20)` is the numlist -5 0 5 10 15 20: only its lowest and highest values widen the axis."""
    base = _y_extent(tmp_path, "yscale(range(-5 20))")
    assert base[0] < -5 and base[1] > 20
    for opt in ("yscale(range(-5 (5) 20))", "yscale(range(-5(5)20))", "ysc(r(20 -5))", "yscale(range(-5 0 5 20))",
                "yscale(range(0 (1) 6 -5 (5) 20))"):
        got = _y_extent(tmp_path, opt)
        assert near(got[0], base[0]) and near(got[1], base[1]), opt
        assert got[2] == base[2], opt                            # the plotted data do not move
    # a step that does not land on the end stops at the last value inside it: -5 (4) 20 ends at 19
    got = _y_extent(tmp_path, "yscale(range(-5 (4) 20))")
    mid = _y_extent(tmp_path, "yscale(range(-5 19))")
    assert near(got[0], mid[0]) and near(got[1], mid[1])


def test_range_one_number_and_narrower_range_follow_the_documented_rule(tmp_path):
    plain = _y_extent(tmp_path, "")
    assert _y_extent(tmp_path, "yscale(range(1 (1) 5))")[:2] == plain[:2]     # inside the data: never narrows
    lo, hi, _ = _y_extent(tmp_path, "yscale(range(40))")                    # one number: expand to include it
    assert hi > 40 and lo < plain[0] + 3 and not near(lo, plain[0], 1e-6)
    lo2, hi2, _ = _y_extent(tmp_path, "yscale(range(-10))")
    assert lo2 < -10 and not near(hi2, plain[1], 1e-6)


@pytest.mark.parametrize("arg", ["-5 (0) 20", "20 (5) -5", "-5 (-5) 20", ". 20", "-5 20 .", "0/5", "-5 to 20",
                                 "a b", "", "-5 (5)", "(5) 20", "nan 3", "1e400 2"])
def test_range_refuses_what_it_cannot_settle(tmp_path, arg):
    it = session(tmp_path)
    with pytest.raises(Unsupported, match="yscale\\(range"):
        it.exec_line(f"twoway line y x, sort yscale(range({arg}))")


def test_numeric_ylabel_exports_ticks_at_values_and_widens_range(tmp_path):
    it = session(tmp_path)
    it.exec_line("twoway (line y x), ylab(-4.5 (3) 8.6 12, nogrid) yscale(range(-6 10))")
    it.exec_line("graph export ticks.svg")
    svg = ElementTree.parse(tmp_path / "ticks.svg")
    labels = [node for node in svg.findall("{*}text") if node.get("text-anchor") == "end"]
    assert [node.text for node in labels] == ["-4.5", "-1.5", "1.5", "4.5", "7.5", "12"]
    positions = [-4.5, -1.5, 1.5, 4.5, 7.5, 12]
    # The lower range end and the highest tick set the bounds before 5% padding.
    lo, hi = -6.9, 12.9
    plot_height = G.H_PT - G.B - G.T
    pixel_y = [G.H_PT - G.B - (v - lo) / (hi - lo) * plot_height for v in positions]
    tick_lines = [node for node in svg.findall("{*}line") if float(node.get("x2")) == G.L - 4]
    assert [float(node.get("y1")) for node in tick_lines] == pytest.approx(pixel_y, abs=.01)
    assert [float(node.get("y")) for node in labels] == pytest.approx([y + 3 for y in pixel_y], abs=.01)
    assert all(float(node.get("x")) == G.L - 6 for node in labels)
    assert plotted(it) == _y_extent(tmp_path, "yscale(range(-6 12))")[2]


def test_numeric_ylabel_crosses_zero_and_uses_reverse_scale(tmp_path):
    it = session(tmp_path)
    it.exec_line("line y x, ylabel(.2 -.3(.1).3) yscale(reverse)")
    labels = [s for s in G._layout(it.graph) if s[0] == "text" and s[-1] == "r"]
    assert [s[3] for s in labels] == ["-.3", "-.2", "-.1", "0", ".1", ".2", ".3"]
    assert all(a[2] > b[2] for a, b in zip(labels, labels[1:]))


def test_labelled_ticks_and_bar_legend_keep_their_data_and_series_mapping(tmp_path):
    it = session(tmp_path, ["gen a = y if inlist(x, 1, 5)", "gen b = y if inlist(x, 2, 6)"])
    plots = "twoway (bar a x) (rcap hi lo x) (bar b x)"
    it.exec_line(plots)
    before = plotted(it)
    it.exec_line(plots + ', xlabel(1.5 "First group" 5.5 "Second group", nogrid labsize(medlarge)) '
                 'ylabel(0(2)8) ylabel(0(2)8, labsize(medlarge)) '
                 'legend(ORDER(3 "Second series" 1 "First series") size(medlarge))')
    shapes = G._layout(it.graph)
    expected = {"First group": 1.5, "Second group": 5.5}
    labels = [s for s in shapes if s[0] == "text" and s[3] in expected]
    assert [s[3] for s in labels] == list(expected)
    assert [it.graph["view"]["xinv"](s[1]) for s in labels] == pytest.approx(list(expected.values()))
    assert [s[3] for s in shapes if s[0] == "text" and s[-1] == "r"] == ["0", "2", "4", "6", "8"]
    keys = [s for s in shapes if s[0] == "text" and s[-1] == "l"]
    assert [s[3] for s in keys] == ["Second series", "First series"]
    assert keys[0][2] > keys[1][2]
    colors = {s[-1][1]: s[5] for s in shapes if s[0] == "rect" and s[-1]}
    assert [s[5] for s in shapes if s[0] == "rect" and s[-1] is None] == [colors[2], colors[0]]
    for index, points in plotted(it).items():
        assert [kind for kind, _ in points] == [kind for kind, _ in before[index]]
        for (kind, values), (_, original_values) in zip(points, before[index]):
            if kind == "seg" and not near(values[0], values[2]):
                # Cap width is fixed in drawing units. Its center and y are data coordinates.
                values = ((values[0] + values[2]) / 2, values[1])
                original_values = ((original_values[0] + original_values[2]) / 2, original_values[1])
            assert values == pytest.approx(original_values)
    it.exec_line("graph export labelled.eps")
    eps = (tmp_path / "labelled.eps").read_bytes()
    assert all(label.encode() in eps for label in (*expected, "First series", "Second series"))


def test_nonbar_legend_key_and_other_xlabel_forms_keep_default_export(tmp_path):
    it = session(tmp_path)
    plots = "twoway (bar y x) (rcap hi lo x)"
    it.exec_line(plots)
    it.exec_line("graph export default.svg")
    it.exec_line(plots + ', xlabel(1(1)8, angle(45)) legend(order(2 "A cap"))')
    it.exec_line("graph export other.svg")
    assert (tmp_path / "other.svg").read_bytes() == (tmp_path / "default.svg").read_bytes()


@pytest.mark.parametrize("arg", ["#6", ', angle(0)', '1 "one"', "-9 20, norescale"])
def test_other_ylabel_forms_keep_default_export(tmp_path, arg):
    it = session(tmp_path)
    it.exec_line("line y x")
    it.exec_line("graph export default.tif")
    it.exec_line(f"line y x, ylabel({arg})")
    it.exec_line("graph export other.tif")
    assert (tmp_path / "other.tif").read_bytes() == (tmp_path / "default.tif").read_bytes()


@pytest.mark.parametrize("opt", ["ylabel(0(0)2)", "ylabel(0(1)2000)", "ylabel(0 1) yscale(log)"])
def test_numeric_ylabel_refuses_invalid_values_before_replacing_graph(tmp_path, opt):
    it = session(tmp_path)
    it.exec_line("line y x")
    previous = it.graph
    with pytest.raises(Unsupported):
        it.exec_line(f"line y x, {opt}")
    assert it.graph is previous


# --- options ----------------------------------------------------------------------

LOOK = 'title("T") subtitle("S") xtitle("X") ytitle("Y") xlabel(1(1)8, angle(45)) ylabel(, angle(0)) ' \
       'scheme(s1mono) graphregion(color(white)) plotregion(margin(0)) note("n") caption("c") xline(3) yline(1) ' \
       'saving(foo, replace) xsize(5) ysize(3) aspectratio(1) xscale(noline) yscale(noline) xtick(1(1)8) text(1 1 "t")'


def test_look_options_are_accepted_and_change_no_plotted_value(tmp_path):
    it = session(tmp_path)
    it.exec_line("twoway (bar y x) (rcap hi lo x)")
    base = plotted(it)
    it.exec_line("twoway (bar y x, color(red*1.2) fcolor(blue) lcolor(black) lwidth(thin) lpattern(dash) fintensity(50) "
                 "blcolor(gs8) bcolor(red) pstyle(p2)) (rcap hi lo x, color(black) msize(small) lwidth(medium)), " + LOOK)
    assert plotted(it) == base
    it.exec_line("twoway scatter y x, ms(oh) mc(black) msymbol(O) msize(large) mfcolor(none) mlcolor(red) yaxis(1) xaxis(1)")
    it.exec_line("twoway line y x, clwidth(medium) clcolor(black) clpattern(solid) lcolor(red) lstyle(p1)")


@pytest.mark.parametrize("cmd,what", [
    ("twoway scatter y x, yaxis(2)", "yaxis"),
    ("twoway scatter y x, xaxis(2)", "xaxis"),
    ("twoway bar y x, horizontal", "horizontal"),
    ("twoway scatter y x, by(x)", "by"),
    ("twoway scatter y x, mlabel(x)", "mlabel"),
    ("twoway line y x, mlabel(x)", "requires scatter"),
    ("twoway scatter y lo x, mlabel(x)", "one y variable"),
    ("twoway scatter y x, recast(line)", "recast"),
    ("twoway scatter y x, connect(l)", "connect"),
    ("twoway line y x, cmissing(yn)", "cmissing"),
    ("twoway scatter y x, xscale(titlegap(2) alt log) yscale(fancy)", "yscale option fancy"),
    ("twoway scatter y x, nosuchoption", "nosuchoption"),
    ("twoway scatter y x, base(a)", "base"),
    ("twoway scatter y x [fw=x]", "weights"),
    ("twoway scatter y x [aw=x]", "weights"),
])
def test_data_options_and_unknown_options_refuse(tmp_path, cmd, what):
    it = session(tmp_path)
    with pytest.raises(Unsupported, match=what):
        it.exec_line(cmd)


@pytest.mark.parametrize("opt", ["mlabposition(6)", "mlabangle(45)", "mlabgap(2)", "mlabcolor(red)"])
def test_unwitnessed_marker_label_styles_refuse(tmp_path, opt):
    it = session(tmp_path, ['gen label = "Oak"'])
    with pytest.raises(Unsupported, match="mlabel.* with " + opt.split("(")[0]):
        it.exec_line(f"scatter y x, mlabel(label) {opt}")


@pytest.mark.parametrize("plot", ["lfit y x", "histogram y", "kdensity y", "tsline y", "function y = x", "area y x",
                                  "scatteri 1 1", "lpolyci y x", "rbar hi lo x", "spike y x", "dropline y x"])
def test_other_plot_types_refuse(tmp_path, plot):
    it = session(tmp_path)
    with pytest.raises(Unsupported, match="twoway plot type"):
        it.exec_line("twoway " + plot)
    with pytest.raises(Unsupported, match="twoway plot type"):
        it.exec_line("twoway (scatter y x) (" + plot + ")")


def test_a_refused_call_leaves_the_current_graph(tmp_path):
    it = session(tmp_path)
    it.exec_line("twoway scatter y x")
    g = it.graph
    with pytest.raises(Unsupported):
        it.exec_line("twoway bar y x, horizontal")
    assert it.graph is g


def test_string_variable_and_arity_errors(tmp_path):
    it = session(tmp_path, ["gen s = \"a\""])
    with pytest.raises(StataError) as e:
        it.exec_line("twoway scatter y s")
    assert e.value.rc == 109
    with pytest.raises(StataError):
        it.exec_line("twoway scatter y")
    with pytest.raises(StataError):
        it.exec_line("twoway bar y lo x")
    with pytest.raises(StataError):
        it.exec_line("twoway rcap y x")
    with pytest.raises(StataError) as e:
        it.exec_line("twoway scatter nosuch x")
    assert e.value.rc == 111


def test_nothing_to_plot_refuses(tmp_path):
    it = session(tmp_path, ["replace y = ."])
    with pytest.raises(Unsupported, match="no plottable points"):
        it.exec_line("twoway scatter y x")


def test_twoway_prints_nothing(tmp_path):
    it = session(tmp_path)
    it.exec_line("twoway scatter y x")
    it.exec_line("graph twoway bar y x")
    assert it.transcript.getvalue() == ""


# --- export -----------------------------------------------------------------------

def read_png(data):
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    pos, chunks = 8, {}
    while pos < len(data):
        n, = struct.unpack(">I", data[pos:pos + 4])
        t, body = data[pos + 4:pos + 8], data[pos + 8:pos + 8 + n]
        assert struct.unpack(">I", data[pos + 8 + n:pos + 12 + n])[0] == zlib.crc32(t + body) & 0xFFFFFFFF
        chunks[t] = chunks.get(t, b"") + body
        pos += 12 + n
    w, h, depth, ctype, _, _, _ = struct.unpack(">IIBBBBB", chunks[b"IHDR"])
    assert (depth, ctype) == (8, 2) and b"IEND" in chunks
    raw = zlib.decompress(chunks[b"IDAT"])
    assert len(raw) == h * (1 + 3 * w)
    return w, h, [raw[y * (1 + 3 * w) + 1:(y + 1) * (1 + 3 * w)] for y in range(h)]


def test_export_png_is_a_valid_image_with_the_bar_where_the_layout_says(tmp_path):
    it = session(tmp_path)
    it.exec_line("twoway bar y x, barwidth(0.5)")
    it.exec_line("graph export p.png, replace")
    w, h, rows = read_png((tmp_path / "p.png").read_bytes())
    assert (w, h) == (round(G.W_PT * 3), round(G.H_PT * 3))
    bar = [s for s in G._layout(it.graph) if s[0] == "rect"][7]       # the tallest bar, x == 8
    cx, cy = (bar[1] + bar[3] / 2) * 3, (G.H_PT - (bar[2] + bar[4] / 2)) * 3
    px = rows[int(cy)][3 * int(cx):3 * int(cx) + 3]
    assert tuple(px) == (0x2f, 0x5d, 0x8a)                               # the bar's fill
    above = rows[int((G.H_PT - bar[2] - bar[4]) * 3) - 12][3 * int(cx):3 * int(cx) + 3]
    assert tuple(above) == (255, 255, 255)                              # white above the top of the bar
    dark = sum(1 for r in rows for i in range(0, len(r), 3) if r[i] < 60 and r[i + 1] < 60 and r[i + 2] < 60)
    assert dark > 200                                                    # axes and text are drawn


def test_export_eps_is_postscript_with_the_layout_numbers(tmp_path):
    it = session(tmp_path)
    it.exec_line("twoway (bar y x) (rcap hi lo x), title(\"A (b)\")")
    it.exec_line("graph export p.eps, replace")
    text = (tmp_path / "p.eps").read_bytes().decode("latin-1")
    assert text.startswith("%!PS-Adobe-3.0 EPSF-3.0\n%%BoundingBox: 0 0 396 288\n") and text.rstrip().endswith("%%EOF")
    assert text.count("showpage") == 1
    assert "(A \\(b\\))" in text
    for s in G._layout(it.graph):
        if s[0] == "rect":
            assert f"{s[1]:.2f} {s[2]:.2f} m" in text


def test_export_is_deterministic(tmp_path):
    it = session(tmp_path)
    it.exec_line("twoway (bar y x) (scatter y x), title(\"t\")")
    for kind in ("png", "eps", "pdf", "svg", "tif"):
        it.exec_line(f"graph export a.{kind}, replace")
        it.exec_line(f"graph export b.{kind}, replace")
        assert (tmp_path / f"a.{kind}").read_bytes() == (tmp_path / f"b.{kind}").read_bytes()


def test_not_found_note_only_when_replace_names_an_absent_file(tmp_path):
    it = session(tmp_path)
    it.exec_line("twoway bar y x")
    it.exec_line("graph export f.eps, replace")
    assert it.transcript.getvalue() == "(file f.eps not found)\nfile f.eps saved as EPS format\n"
    it.transcript.seek(0)
    it.transcript.truncate()
    it.exec_line("graph export f.eps, replace")                  # now it exists
    assert it.transcript.getvalue() == "file f.eps saved as EPS format\n"
    it.transcript.seek(0)
    it.transcript.truncate()
    it.exec_line("graph export g.png")                           # no replace, absent: no note
    assert it.transcript.getvalue() == "file g.png saved as PNG format\n"
    with pytest.raises(StataError) as e:
        it.exec_line("graph export g.png")
    assert e.value.rc == 602
    it.transcript.seek(0)
    it.transcript.truncate()
    it.exec_line("graph export h, as(png) replace")              # as() supplies the extension
    assert it.transcript.getvalue() == "(file h.png not found)\nfile h.png saved as PNG format\n"


def test_histogram_export_gains_the_note_too(tmp_path):
    it = session(tmp_path)
    it.exec_line("histogram y")
    it.transcript.seek(0)
    it.transcript.truncate()
    it.exec_line("graph export h.pdf, replace")
    assert it.transcript.getvalue() == "(file h.pdf not found)\nfile h.pdf saved as PDF format\n"


@pytest.mark.parametrize("ext", ["tiff", "emf", "wmf", "jpg", "jpeg", "ps"])
def test_other_export_formats_stay_unsupported(tmp_path, ext):
    it = session(tmp_path)
    it.exec_line("twoway bar y x")
    with pytest.raises(Unsupported, match="graph export as " + ext):
        it.exec_line(f"graph export z.{ext}, replace")
    assert not (tmp_path / f"z.{ext}").exists()
    assert it.transcript.getvalue() == ""


def test_export_without_a_graph_and_named_graphs(tmp_path):
    it = session(tmp_path)
    with pytest.raises(StataError) as e:
        it.exec_line("graph export a.png, replace")
    assert e.value.rc == 693
    it.exec_line("twoway bar y x, name(first)")
    it.exec_line("twoway scatter y x, name(second)")
    it.exec_line("graph export one.eps, name(first) replace")
    it.exec_line("graph export two.eps, replace")                # the current graph is the last one drawn
    assert (tmp_path / "one.eps").read_bytes() != (tmp_path / "two.eps").read_bytes()
    with pytest.raises(StataError) as e:
        it.exec_line("graph export three.eps, name(nosuch) replace")
    assert e.value.rc == 111
    it.exec_line("twoway line y x")
    it.exec_line("graph export four.eps, name(Graph) replace")
    assert (tmp_path / "four.eps").exists()


def test_export_to_missing_directory_errors(tmp_path):
    it = session(tmp_path)
    it.exec_line("twoway bar y x")
    with pytest.raises(StataError) as e:
        it.exec_line("graph export nodir/a.png, replace")
    assert e.value.rc == 603


def test_browser_build_collects_png_and_eps_exports():
    do = ("set obs 4\ngen x = _n\ngen y = x\ntwoway bar y x\n"
          "graph export a.png, replace\ngraph export b.eps, replace\ngraph export c.svg, replace\n"
          "graph export d.pdf, replace\n")
    log, figures, code = run_with_figures(do, {})
    assert code == 0, log
    names = sorted(n for n, _ in figures)
    assert names == ["a.png", "b.eps", "c.svg"]
    assert dict(figures)["a.png"][:8] == b"\x89PNG\r\n\x1a\n"
    assert dict(figures)["b.eps"].startswith(b"%!PS-Adobe")
    log, figures, code = run_with_figures("set obs 2\ngen x = _n\ntwoway lfit x x\n", {})
    assert code == 2 and figures == []


def test_browser_worker_outputs_include_graphs_and_csv_from_one_run():
    do = """set obs 4
generate x = _n
generate y = x * 2 + mod(_n, 2)
twoway bar y x
graph export graph.PNG
graph export print.eps
graph export screen.svg
graph export report.pdf
clear
set obs 48
generate g = mod(_n, 6)
generate h = ceil(_n / 6)
generate x = mod(_n * _n, 17)
generate y = 2 * x + g + mod(_n, 7)
reghdfe y x, absorb(g h) cluster(g)
est store model
esttab model using rows.csv, replace mtitle(model) se b(%12.4f) star(* 0.1 ** 0.05 *** 0.01) s(N r2_a, fmt(%9.0f %9.4f %9.4f)) compress nogaps
"""
    log, figures, csvs, code = run_with_outputs(do, {})
    assert code == 0, log
    assert sorted(dict(figures)) == ["graph.PNG", "print.eps", "screen.svg"]
    assert [name for name, _ in csvs] == ["rows.csv"]


# --- the EX9SDT Appendix shape ----------------------------------------------------

EX9 = """
set obs 60
gen x = ceil(_n/10)
gen m_inv=.
gen hi_inv=.
gen li_inv=.
gen m_con=.
gen hi_con=.
gen li_con=.
gen m_dis=.
gen hi_dis=.
gen li_dis=.
replace m_inv=3.5 if x==1
replace hi_inv=m_inv+invttail(500-1,0.025)*(1.1/sqrt(500)) if x==1
replace li_inv=m_inv-invttail(500-1,0.025)*(1.1/sqrt(500)) if x==1
replace m_con=3.3 if x==2
replace hi_con=m_con+invttail(500-1,0.025)*(1.2/sqrt(500)) if x==2
replace li_con=m_con-invttail(500-1,0.025)*(1.2/sqrt(500)) if x==2
replace m_dis=3.4 if x==3
replace hi_dis=m_dis+invttail(500-1,0.025)*(1.3/sqrt(500)) if x==3
replace li_dis=m_dis-invttail(500-1,0.025)*(1.3/sqrt(500)) if x==3
"""


def ex9_session(tmp_path):
    from ose.errors import StataError as SE
    it = Interp(cwd=str(tmp_path), out=io.StringIO())
    for ln in EX9.strip().splitlines():
        try:
            it.exec_line(ln)
        except (SE, Unsupported) as exc:
            if "invttail" in ln:
                pytest.skip("invttail is not on this base")
            raise exc
    it.transcript = io.StringIO()
    return it


def test_appendix_shape_bars_and_caps_carry_the_computed_values(tmp_path):
    it = ex9_session(tmp_path)
    (tmp_path / "Figures" / "Appendix").mkdir(parents=True)
    it.exec_line('graph twoway (bar m_inv x, color(navy)) (rcap hi_inv li_inv x) (bar m_con x, color(gs6)) '
                 '(rcap hi_con li_con x) (bar m_dis x, color(sand)) (rcap hi_dis li_dis x), xlabel(2 "First") '
                 'xscale(noline) xtitle("") ylabel(1(1)5) yscale(range(1 5)) legend(order(1 "A" 3 "B" 5 "C"))')
    pl = plotted(it)
    assert sorted(pl) == [0, 1, 2, 3, 4, 5]
    for pi, (xv, mean) in zip((0, 2, 4), ((1, 3.5), (2, 3.3), (3, 3.4))):
        (kind, (cx, top, base)), = pl[pi]                       # ten rows per x, one bar
        assert kind == "bar" and near(cx, xv) and near(top, mean, 1e-6) and near(base, 0.0)
    for pi, (xv, mean, sd) in zip((1, 3, 5), ((1, 3.5, 1.1), (2, 3.3, 1.2), (3, 3.4, 1.3))):
        stems = [d for k, d in pl[pi] if k == "seg" and near(d[0], d[2])]
        assert len(stems) == 1
        half = 1.9647 * sd / 500 ** 0.5
        assert near(stems[0][0], xv) and abs(stems[0][1] - (mean + half)) < 1e-3 and abs(stems[0][3] - (mean - half)) < 1e-3
    it.exec_line("graph export Figures/Appendix/figA2.eps, replace")
    assert it.transcript.getvalue() == ("(file Figures/Appendix/figA2.eps not found)\n"
                                        "file Figures/Appendix/figA2.eps saved as EPS format\n")
    assert (tmp_path / "Figures/Appendix/figA2.eps").read_bytes().startswith(b"%!PS-Adobe")


def test_export_replaces_a_read_only_hard_linked_file_without_touching_the_other_link(tmp_path):
    cache = tmp_path / "cache.bin"
    cache.write_bytes(b"authors' earlier figure")
    (tmp_path / "out").mkdir()
    os.link(cache, tmp_path / "out" / "f.png")
    os.chmod(cache, 0o444)
    it = session(tmp_path)
    it.exec_line("twoway bar y x")
    it.exec_line("graph export out/f.png, replace")
    assert it.transcript.getvalue() == "file out/f.png saved as PNG format\n"       # the file was there: no note
    assert cache.read_bytes() == b"authors' earlier figure"
    assert (tmp_path / "out" / "f.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["f.png"]


@pytest.mark.parametrize("kind", ["line", "scatter"])
def test_standalone_plot_command_is_one_plot_twoway(tmp_path, kind):
    opts = ('if x > 2, yscale(range(0 14)) ylabel(0 "0%" 7 "7%" 14 "14%", angle(0)) '
            'xlabel(1 "A" 2 "B") ytitle("") title("") sort')
    a = session(tmp_path, [f"{kind} y x {opts}"])
    b = session(tmp_path, [f"twoway {kind} y x {opts}"])
    assert plotted(a) == plotted(b)
    assert a.graph["yscale"] == b.graph["yscale"] and a.graph["title"] == b.graph["title"] == ""


def test_standalone_plot_refusals_and_scalar_abbreviation(tmp_path):
    it = session(tmp_path)
    with pytest.raises(Unsupported):
        it.exec_line("line y x, by(x)")
    with pytest.raises(Unsupported):
        it.exec_line("scatter y x [fw=x]")
    it.exec_line("sc k = 3")          # `sc` stays scalar; scatter takes only its full name
    assert it.scalars["k"] == 3


def unpackbits(b):
    out, i = bytearray(), 0
    while i < len(b):
        n = b[i] if b[i] < 128 else b[i] - 256
        if n >= 0:
            out += b[i + 1:i + 2 + n]
            i += 2 + n
        elif n != -128:
            out += bytes([b[i + 1]]) * (1 - n)
            i += 2
        else:
            i += 1
    return bytes(out)


def test_packbits_round_trips_runs_literals_and_long_pieces():
    from ose.commands.figure import _packbits
    rows = [b"", b"a", b"ab", b"aab", b"aaa", b"x" * 128, b"x" * 129, b"x" * 130, b"x" * 131, b"x" * 300,
            bytes(range(256)) * 2, b"ab" * 200 + b"c" * 5 + b"de", b"\xff" * 3564]
    for r in rows:
        assert unpackbits(_packbits(r)) == r, r[:20]
    assert len(_packbits(b"\xff" * 3564)) == 2 * 28                   # 27 full runs of 128 and one of 108


def read_tif(data):
    """A reader for the baseline layout we write (TIFF 6.0): little-endian, one IFD, RGB 8-bit, uncompressed, one strip."""
    assert data[:4] == b"II*\x00"
    ifd, = struct.unpack("<I", data[4:8])
    n, = struct.unpack("<H", data[ifd:ifd + 2])
    tags = {}
    for i in range(n):
        tag, typ, count, val = struct.unpack("<HHII", data[ifd + 2 + 12 * i:ifd + 14 + 12 * i])
        tags[tag] = (typ, count, val & 0xFFFF if typ == 3 and count == 1 else val)
    assert struct.unpack("<I", data[ifd + 2 + 12 * n:ifd + 6 + 12 * n]) == (0,)       # one image
    assert list(tags) == sorted(tags)                                                    # ascending, as 6.0 requires
    assert tags[259][2] == 32773 and tags[262][2] == 2 and tags[277][2] == 3             # PackBits, RGB, 3 samples
    o = tags[258][2]
    assert struct.unpack("<HHH", data[o:o + 6]) == (8, 8, 8)
    w, h = tags[256][2], tags[257][2]
    assert tags[278][2] == h
    start = tags[273][2]
    pix = unpackbits(data[start:start + tags[279][2]])
    assert len(pix) == 3 * w * h and start + tags[279][2] == len(data)
    return w, h, [pix[y * 3 * w:(y + 1) * 3 * w] for y in range(h)]


def test_export_tif_holds_the_same_pixels_as_the_png(tmp_path):
    it = session(tmp_path)
    it.exec_line("twoway (bar y x) (rcap hi lo x), title(\"t\")")
    it.exec_line("graph export p.png, replace")
    it.exec_line("graph export p.tif, replace")
    assert read_tif((tmp_path / "p.tif").read_bytes()) == read_png((tmp_path / "p.png").read_bytes())


def test_export_tif_note_says_tiff(tmp_path):
    # Census 11-27: every tif write note (53, both wordings) names the format TIFF.
    it = session(tmp_path)
    it.exec_line("twoway bar y x")
    it.transcript.truncate(0), it.transcript.seek(0)
    it.exec_line("graph export g.tif")
    it.exec_line("graph export h, as(tif) replace")
    assert it.transcript.getvalue() == ("file g.tif saved as TIFF format\n"
                                        "(file h.tif not found)\nfile h.tif saved as TIFF format\n")
    with pytest.raises(Unsupported):
        it.exec_line("graph export k.tiff, replace")                      # no witness for the .tiff spelling


def test_yscale_range_numlist_covers_its_extremes(tmp_path):
    # An invented numlist with spaces around the step gives the same axis as its two ends.
    def axis(opt):
        it = session(tmp_path)
        it.exec_line(f"twoway line y x, yscale(range({opt}))")
        return it.graph["yscale"]["range"]
    assert axis("-0.5 (0.5) 2") == axis("-0.5 2") == (-0.5, 2.0)
    for bad in ("1 (0.5) x", "0/3"):                                     # a/b has no graph witness yet
        with pytest.raises(Unsupported):
            axis(bad)


def test_rspike_coordinates_styles_and_missing_filter(tmp_path):
    it = session(tmp_path, ["replace lo = . in 3", "replace hi = . in 5"])
    it.exec_line("twoway (rspike hi lo x if x <= 5, lcolor(gray) lwidth(medthick))")
    spikes = plotted(it)[0]
    assert [kind for kind, _ in spikes] == ["seg"] * 3
    for (_, (x0, y0, x1, y1)), x in zip(spikes, (1, 2, 4), strict=True):
        assert (x0, y0, x1, y1) == pytest.approx((x, x * x / 10 + 1, x, x * x / 10 - 1))
    strokes = [shape for shape in G._layout(it.graph) if shape[0] == "line" and shape[-1]]
    assert all(shape[5:7] == ("#808080", 1.25) for shape in strokes)
    with pytest.raises(Unsupported, match="lpattern"):
        it.exec_line("twoway rspike lo hi x, lpattern(dash)")


def test_grouped_rspike_save_and_ordered_scatter_legend(tmp_path):
    it = session(tmp_path, [
        "gen group = cond(x <= 4, 7, 2)",
        'label define panels 2 "Upland" 7 "Coast"',
        "label values group panels",
    ])
    it.exec_line(
        'twoway (scatter y x if x < 5, mcolor(gray)) (scatter y x if x > 4, mcolor(black)) '
        '(rspike lo hi x if x != 4, lcolor(black) lwidth(2)), '
        'by(group, r(1) title("", size(large) position(11)) note("")) subtitle(, size(medsmall)) '
        'legend(pos(6) col(2) order(2 1) label(1 "Coastal") label(2 "Highland")) '
        'xlabel(1 "One" 8 "Eight", labcolor(gray)) xtick(1 3 8) yline(1) '
        'xtitle("Position", size(medsmall) color(gray)) ylabel(-1(2)7, labcolor(gray)) xsize(6)'
    )
    graph = it.graph
    assert G._canvas_size(graph) == (432, 288)
    assert [panel["title"] for panel in graph["children"]] == ["Upland", "Coast"]
    shapes = G._layout(graph)
    # The subtitle's size() and its explicit black reach each panel title through the scheme heading.
    titles = [shape for shape in shapes if shape[0] == "text" and shape[3] in {"Upland", "Coast"}]
    assert len(titles) == 2 and all(len(shape) == 7 and shape[6] == "#000000" for shape in titles)
    assert titles[0][5] == titles[1][5] < 8
    assert [shape[3] for shape in shapes if shape[0] == "text" and shape[3] in {"Highland", "Coastal"}] == [
        "Highland", "Coastal"
    ]
    assert [shape[3] for shape in shapes if shape[0] == "dot" and shape[4] is None] == ["#000000", "#808080"]
    assert sum(shape[0] == "line" and shape[-1] is not None and shape[-1][0] == "rspike"
               for shape in shapes) == 7
    it.exec_line('graph save "groups.gph", replace')
    assert b'Highland' in (tmp_path / "groups.gph").read_bytes()


@pytest.mark.parametrize("options, message", [
    ('scheme(other)', 'scheme'),
    ('xlabel(1 "One", labgap(4))', 'labgap'),
    ('ylabel(1, format(%9.2f))', 'format'),
    ('xtick(abc)', 'xtick'),
    ('xsize(0)', 'xsize'),
    ('legend(pos(6) col(3))', 'legend'),
])
def test_grouped_graph_refuses_unsupported_look_by_name(tmp_path, options, message):
    it = session(tmp_path, ["gen g = x > 4"])
    with pytest.raises(Unsupported, match=message):
        it.exec_line(f"twoway (scatter y x), by(g, r(1)) {options}")
