"""coefplot, graph copy, graph combine and graph drop (invented data).

The numeric contract is the four-model example in our figure specification: four stored margins-style
results with coefficients ["other", "effect"], b and V chosen by hand, the endpoints b +/- z(0.975) * sqrt(v) worked
out there to eight decimals. Values are read back from the layout's shapes through the axis inverse, so a point at the
wrong height or an interval with the wrong ends fails."""
import io
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "engine"))

from ose import commands  # noqa: F401
from ose.commands import graph as G
from ose.errors import StataError, Unsupported
from ose.interp import Interp

# series label, b, v, expected lower, expected upper (figure specification, invented example)
EXAMPLE = [("A", 0.08, 0.000400, 0.04080072, 0.11919928),
           ("B", -0.02, 0.000100, -0.03959964, -0.00040036),
           ("C", 0.12, 0.000900, 0.06120108, 0.17879892),
           ("D", 0.01, 0.000225, -0.01939946, 0.03939946)]

CALL = ('coefplot (m1, label("A")) (m2, label("B")) ///\n (m3, label("C")) (m4, label("D")), keep ( effect) vertical '
        'yline(0) ylabel(-0.04(.04).2) xlabel("") title ("Example") legend(position(6)) ytitle("Effect") level(95)')


def session(tmp_path):
    it = Interp(cwd=str(tmp_path), out=io.StringIO())
    it.exec_line("clear")
    it.transcript = io.StringIO()
    return it


def seed(it):
    # Inserted in reverse order; the active result carries a different `effect`, which must not be used.
    for k in (4, 3, 2, 1):
        _, b, v, _, _ = EXAMPLE[k - 1]
        it.estimates[f"m{k}"] = {"cmd": "margins", "_b": np.array([0.50, b]), "V": np.diag([0.01, v]),
                                 "_colnames": ["other", "effect"]}
    it.e = {"cmd": "margins", "_b": np.array([0.5, 0.9]), "V": np.diag([0.01, 0.01]), "_colnames": ["other", "effect"]}


def readback(it):
    """[(plot index, kind, x, y or (lo, hi))] in data units, from the shapes of the current graph."""
    shapes = G._layout(it.graph)
    view = it.graph["view"]
    out = []
    for s in shapes:
        tag = s[-1]
        if not isinstance(tag, tuple):
            continue
        if s[0] == "dot":
            out.append((tag[1], "dot", view["xinv"](s[1]), view["yinv"](s[2])))
        elif tag[0] == "rcap" and s[0] == "line" and abs(s[1] - s[3]) < 1e-9 and abs(s[2] - s[4]) > 1e-9:
            lo, hi = sorted((view["yinv"](s[2]), view["yinv"](s[4])))
            out.append((tag[1], "ci", view["xinv"](s[1]), (lo, hi)))
        elif tag[0] == "ref":
            out.append((None, "ref", tag[1], tag[2]))
    return out, shapes


def test_spec_example_points_and_intervals(tmp_path):
    it = session(tmp_path)
    seed(it)
    it.exec_line(CALL.replace("///\n", ""))
    assert it.transcript.getvalue() == ""          # coefplot prints nothing
    got, _ = readback(it)
    dots = [r for r in got if r[1] == "dot"]
    cis = [r for r in got if r[1] == "ci"]
    assert len(dots) == 4 and len(cis) == 4
    # Declaration order A, B, C, D: plots alternate interval then point, so point p is plot 2p+1.
    dots.sort(key=lambda r: r[0])
    cis.sort(key=lambda r: r[0])
    for (label, b, v, lo, hi), d, c in zip(EXAMPLE, dots, cis):
        assert d[3] == pytest.approx(b, abs=5e-9)
        assert c[3][0] == pytest.approx(lo, abs=5e-9)
        assert c[3][1] == pytest.approx(hi, abs=5e-9)
        assert d[2] == pytest.approx(c[2], abs=1e-9)    # a point and its interval share x
    xs = [d[2] for d in dots]
    assert xs == sorted(xs) and len(set(np.round(xs, 9))) == 4   # four distinct positions, left to right
    assert all(abs(x - 1) <= 0.3 + 1e-12 for x in xs)              # all within 0.3 of the one coefficient
    assert [r for r in got if r[1] == "ref"] == [(None, "ref", "y", 0.0)]
    assert [p["label"] for p in it.graph["plots"] if p["type"] == "scatter"] == ["A", "B", "C", "D"]


def test_offsets_follow_the_documented_rule(tmp_path):
    it = session(tmp_path)
    seed(it)
    it.exec_line(CALL.replace("///\n", ""))
    pos = [p["series"][0]["x"][0] for p in it.graph["plots"] if p["type"] == "scatter"]
    assert pos == pytest.approx([1 - 0.225, 1 - 0.075, 1 + 0.075, 1 + 0.225])
    it.exec_line('coefplot (m1) (m2, offset(0.4)), keep(effect) vertical nooffsets')
    pos = [p["series"][0]["x"][0] for p in it.graph["plots"] if p["type"] == "scatter"]
    assert pos == pytest.approx([1.0, 1.4])


def test_active_result_and_t_quantile_from_regress(tmp_path):
    """After regress the interval is the one regress printed (t on e(df_r)), read from its own table."""
    it = Interp(cwd=str(tmp_path), out=io.StringIO())
    for ln in ("clear", "set obs 12", "gen double x = _n", "gen double y = 2 + 0.5*x + mod(_n*7, 5) - 2"):
        it.exec_line(ln)
    it.transcript = io.StringIO()
    it.exec_line("regress y x")
    row = [ln for ln in it.transcript.getvalue().splitlines() if ln.strip().startswith("x |")][0]
    lo_printed, hi_printed = (float(t) for t in row.split()[-2:])
    b_printed = float(row.split()[2])
    it.exec_line("coefplot, keep(x) vertical yline(0)")
    got, _ = readback(it)
    ci = [r for r in got if r[1] == "ci"][0]
    dot = [r for r in got if r[1] == "dot"][0]
    assert dot[3] == pytest.approx(b_printed, abs=5e-8)
    assert ci[3][0] == pytest.approx(lo_printed, abs=5e-7)
    assert ci[3][1] == pytest.approx(hi_printed, abs=5e-7)
    assert it.graph["plots"][0]["coefs"] == ["x"]

    before = it.graph
    with pytest.raises(Unsupported, match=r"option omitted$"):
        it.exec_line("coefplot, keep(x) omitted")
    assert it.graph is before and it.graphs["Graph"] is before


def test_stored_factor_plot_distinguishes_empty_and_missing_metadata(tmp_path):
    it = session(tmp_path)
    for model, estimate in (("first", 0.0), ("second", 0.2)):
        it.estimates[model] = {"cmd": "regress", "_colnames": ["2.a", "_cons"],
                               "_b": np.array([estimate, 1.0]), "V": np.diag([0.01, 0.04]),
                               "_factor_references": ()}
    call = ('coefplot first, bylabel(First) || second, bylabel(Second) ||, '
            'keep(*:) drop(_cons) omitted baselevels coeflabels(2.a = "Second level") '
            'headings(2.a = "Factor")')
    it.exec_line(call)
    before = it.graph
    shapes = G._layout(before)
    assert sum(shape[0] == "dot" for shape in shapes) == 2
    assert not any(shape[0] == "ring" for shape in shapes)
    first_interval = before["children"][0]["plots"][0]
    assert len(first_interval["x"]) == 1
    assert first_interval["y1"][0] < 0 < first_interval["y2"][0]

    del it.estimates["second"]["_factor_references"]
    with pytest.raises(Unsupported, match="second has no stored factor reference metadata"):
        it.exec_line(call)
    assert it.graph is before and it.graphs["Graph"] is before


def test_compact_bottom_title_survives_save_and_export(tmp_path):
    import xml.etree.ElementTree as ET

    it = session(tmp_path)
    models = []
    for panel in range(1, 9):
        name = f"m{panel}"
        it.estimates[name] = {"cmd": "regress", "_colnames": ["2.a", "_cons"],
                              "_b": np.array([panel / 50, 1.0]), "V": np.diag([0.01, 0.04]),
                              "_factor_references": ((0, "1.a"),)}
        models.append(f"{name}, bylabel(P{panel})")
    call = ("coefplot " + " || ".join(models) + ' ||, keep(*:) drop(_cons) omitted baselevels '
            'coeflabels(1.a = "First level" 2.a = "Second level") headings(1.a = "Factor") '
            'xtitle("Estimated difference") xline(0) byopts(compact cols(4))')
    style = "gr_edit .b2title.style.editstyle size(small) editcopy"
    append = "gr_edit .b2title.text.Arrpush Restricted sample"
    it.exec_line(call)
    it.exec_line("graph export before.svg")
    it.exec_line(style)
    it.exec_line("graph export empty.svg")
    assert (tmp_path / "empty.svg").read_bytes() == (tmp_path / "before.svg").read_bytes()
    it.exec_line(append)
    it.exec_line("graph export after.svg")
    it.exec_line("graph save after")

    before, after, saved = [ET.parse(tmp_path / file).getroot()
                            for file in ("before.svg", "after.svg", "after.gph")]
    assert ET.tostring(saved) == ET.tostring(after)
    assert before.get("width") == after.get("width")
    assert int(after.get("height")) - int(before.get("height")) == G.BOTTOM_TITLE_STEP
    assert float(after[0].get("height")) == float(after.get("height"))
    assert [ET.tostring(node) for node in before[1:]] == [ET.tostring(node) for node in after[1:-1]]
    axis = next(node for node in after if node.text == "Estimated difference")
    note = after[-1]
    assert note.text == "Restricted sample"
    assert int(note.get("font-size")) < int(axis.get("font-size"))
    assert float(axis.get("y")) < float(note.get("y")) < float(after.get("height"))

    it.exec_line(call)
    it.exec_line(style)
    it.exec_line("graph export fresh.svg")
    assert (tmp_path / "fresh.svg").read_bytes() == (tmp_path / "before.svg").read_bytes()

    it.exec_line(call)
    it.exec_line(append)
    it.exec_line("graph export default.svg")
    default_note = ET.parse(tmp_path / "default.svg").getroot()[-1]
    assert default_note.text == note.text
    assert int(note.get("font-size")) < int(default_note.get("font-size"))


def test_horizontal_default_puts_first_coefficient_on_top(tmp_path):
    it = session(tmp_path)
    it.estimates["m"] = {"_b": np.array([1.0, -1.0, 3.0]), "V": np.diag([0.04, 0.09, 1.0]), "_colnames": ["a", "b", "_cons"]}
    it.exec_line("coefplot m, drop(_cons) xline(0)")
    sc = [p for p in it.graph["plots"] if p["type"] == "scatter"][0]["series"][0]
    assert list(sc["x"]) == [1.0, -1.0] and list(sc["y"]) == [2.0, 1.0]
    assert it.graph["yticks"] == [(2.0, "a"), (1.0, "b")]
    shapes = G._layout(it.graph)
    caps = [s for s in shapes if s[0] == "line" and isinstance(s[-1], tuple) and s[-1][0] == "rcap"]
    assert caps and all(abs(s[2] - s[4]) < 1e-9 for s in caps[::3])      # the interval itself runs along x


@pytest.mark.parametrize("call", [
    "coefplot m",                                    # no keep()/drop(): is _cons drawn?
    "coefplot m, keep(a) eform",                     # transform
    "coefplot m, keep(a) levels(95 90)",
    "coefplot (m n), keep(a)",                       # two models in one plot
    "coefplot m || m, keep(a)",                      # last subgraph with options: its own or global?
    "coefplot m || || m ||, keep(a)",                # empty subgraph
    "coefplot m, keep(a) || m ||, keep(a)",          # data option at subgraph level
    "coefplot m || m ||, keep(a) eform",
    "coefplot m, keep(eq:a)",
    "coefplot m, keep(z)",                           # nothing to draw
    "coefplot m, keep(o)",                           # zero variance (omitted / base)
    "coefplot nosuch, keep(a)",
    "coefplot m, keep(a) xscale(log)",
    "coefplot m, keep(a) by(x)",
])
def test_refusals(tmp_path, call):
    it = session(tmp_path)
    it.estimates["m"] = {"_b": np.array([1.0, 0.0]), "V": np.diag([0.04, 0.0]), "_colnames": ["a", "o"]}
    it.estimates["n"] = it.estimates["m"]
    with pytest.raises(Unsupported):
        it.exec_line(call)


def test_5t2u2k_graph_lifecycle(tmp_path):
    """The author's sequence: plot, copy p1, plot, copy p2, combine p1 p2, drop p1 p2; all silent."""
    it = session(tmp_path)
    seed(it)
    one = CALL.replace("///\n", "")
    it.exec_line(one)
    first = it.graph
    it.exec_line(" graph copy p1")
    it.exec_line(one.replace('"Example"', '"Second"'))
    it.exec_line("  graph copy p2")
    it.exec_line('   graph combine p1 p2 ,  title("Both")')
    kid = it.graph["children"][0]
    assert it.graph["kind"] == "combine" and kid is not first and G._layout(kid) == G._layout(first)   # p1 is a snapshot
    assert (it.graph["rows"], it.graph["cols"]) == (1, 2)
    it.exec_line("  graph drop p1 p2")
    assert "p1" not in it.graphs and "p2" not in it.graphs
    assert it.transcript.getvalue() == ""
    it.exec_line("graph export both.svg, replace")
    it.exec_line("graph export both.png, replace")
    assert os.path.getsize(tmp_path / "both.svg") > 0 and os.path.getsize(tmp_path / "both.png") > 0
    shapes = G._layout(it.graph)
    left = [s for s in shapes if s[0] == "dot" and s[1] < G.W_PT / 2]
    right = [s for s in shapes if s[0] == "dot" and s[1] >= G.W_PT / 2]
    assert len(left) == 4 and len(right) == 4


def test_combine_refuses_what_is_not_in_memory(tmp_path):
    it = session(tmp_path)
    seed(it)
    it.exec_line("coefplot m1, keep(effect)")
    with pytest.raises(Unsupported):
        it.exec_line("graph combine Graph p9")
    with pytest.raises(Unsupported):
        it.exec_line("graph combine Graph, xcommon")
    it.exec_line("graph copy p1")
    with pytest.raises(Unsupported):
        it.exec_line("graph copy p1")              # existing name, no replace: wording unwitnessed
    it.exec_line("graph copy p1, replace")
    it.exec_line("graph drop _all")
    with pytest.raises(StataError):
        it.exec_line("graph export x.svg")


SUB = ('coefplot  A, bylabel(First outcome)  subtitle(, size(small)) || B , bylabel(Second outcome) || C , '
       'bylabel(Third isn\'t quoted) || , keep( effect) xline(0) ylabe(1 "ATE") level(95)')
# name, b, v, df_r; ends worked out by hand: b +/- t(0.975, 40) * sqrt(v), t(0.975, 40) = 2.0210753903062715
SUBS = [("A", 0.05, 0.0004, 40), ("B", -0.03, 0.0001, 40), ("C", 0.11, 0.0009, 40)]
T40 = 2.0210753903062715


def test_subgraphs_one_panel_each_on_a_shared_value_axis(tmp_path):
    it = session(tmp_path)
    for name, b, v, df in SUBS:
        it.estimates[name] = {"cmd": "regress", "_b": np.array([b, 1.0]), "V": np.diag([v, 0.25]),
                              "_colnames": ["effect", "_cons"], "df_r": df}
    it.exec_line(SUB)
    assert it.transcript.getvalue() == ""
    g = it.graph
    assert g["kind"] == "combine" and (g["rows"], g["cols"]) == (2, 2)
    assert [k["title"] for k in g["children"]] == ["First outcome", "Second outcome", "Third isn't quoted"]
    G._layout(g)
    ranges = set()
    for kid, (name, b, v, df) in zip(g["children"], SUBS):
        it.graph = kid
        got, _ = readback(it)
        dots = [r for r in got if r[1] == "dot"]
        assert len(dots) == 1 and dots[0][2] == pytest.approx(b, abs=5e-9)   # horizontal: estimate along x
        caps = [p for p in kid["plots"] if p["type"] == "rcap"][0]
        assert caps["coefs"] == ["effect"]
        assert caps["y1"][0] == pytest.approx(b - T40 * v ** 0.5, abs=1e-12)
        assert caps["y2"][0] == pytest.approx(b + T40 * v ** 0.5, abs=1e-12)
        assert [r for r in got if r[1] == "ref"] == [(None, "ref", "x", 0.0)]
        ranges.add(kid["xscale"]["range"])
    assert len(ranges) == 1
    lo, hi = ranges.pop()
    assert lo == pytest.approx(-0.03 - T40 * 0.01) and hi == pytest.approx(0.11 + T40 * 0.03)
    it.graph = g
    it.exec_line("graph export sub.png, replace")
    assert os.path.getsize(tmp_path / "sub.png") > 0


MATRIX_CALL = ('coefplot matrix(orchard[,2]) ||, ci((4 1)) keep(*:) '
               'coeflabels(late = "Late harvest" early = "Early crop" frost = "Frost, mist" clay = "Clay") '
               'eqlabels("{bf:Season}" "Soil & weather", asheadings) '
               'xlabel(-.3(.15).3) xtick(-.225(.15).225) xline(0) xtitle("{bf:Fruit share}")')


def seed_matrix(it):
    from ose import missing
    from ose.commands.matrix import Matrix

    blank, extended = missing.SYSMISS, missing.EXT["c"]
    it.e = {"results": Matrix(np.array([[blank, 0, 70, extended], [0.09, -0.11, 80, -0.37],
                                        [blank, 0.27, 90, 0.16], [0.42, 0.32, 100, 0.24]]),
                              ["early", "late", "clay", "frost"], re=["season", "season", "soil", "soil"])}
    it.exec_line("matrix orchard = e(results)")


def test_matrix_plot_export_reads_selected_columns_in_row_order(tmp_path):
    import xml.etree.ElementTree as ET

    it = session(tmp_path)
    seed_matrix(it)
    it.exec_line(MATRIX_CALL)
    assert it.transcript.getvalue().strip() == "(orchard: CI1 missing for some coefficients)"
    it.exec_line("graph export orchard.svg, as(svg)")
    it.exec_line("graph export orchard.png, as(png)")
    svg = ET.parse(tmp_path / "orchard.svg").getroot()
    ns = {"s": "http://www.w3.org/2000/svg"}
    texts = {e.text: e.attrib for e in svg.findall("s:text", ns)}
    rows = ["Season", "Early crop", "Late harvest", "Soil & weather", "Clay", "Frost, mist"]
    assert sorted(rows, key=lambda label: float(texts[label]["y"])) == rows
    assert "Fruit share" in texts and "Reference level" in texts
    assert (tmp_path / "orchard.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    origin = float(texts["0"]["x"])
    units = (float(texts[".3"]["x"]) - origin) / .3 if ".3" in texts else (float(texts["0.3"]["x"]) - origin) / .3
    marks = svg.findall("s:circle", ns)
    assert [(float(mark.get("cx")) - origin) / units for mark in marks] == pytest.approx(
        [-0.11, 0.27, 0.32], abs=0.0001)
    whiskers = [el for el in svg.findall("s:line", ns)
                if el.get("stroke") == marks[0].get("fill") and el.get("y1") == el.get("y2")]
    assert len(whiskers) == 2
    for w, expected in zip(whiskers, [(-0.37, 0.09), (0.24, 0.42)]):
        assert [(float(w.get(k)) - origin) / units for k in ("x1", "x2")] == pytest.approx(expected, abs=0.0001)
    assert len(svg.findall("s:polyline", ns)) == 2  # one hollow reference and its legend key


@pytest.mark.parametrize("old,new", [
    ("[,2]", "[1,2]"),
    ("ci((4 1))", "ci((4 8))"),
    ("ci((4 1))", "ci((4 1) (1 4))"),
    ("ci((4 1))", "ci((1 4))"),
    ("keep(*:)", "keep(early)"),
    ("xtick(-.225(.15).225)", "xtick(-.225(0).225)"),
    ("||,", "|| matrix(orchard[,2]) ||,"),
    ("asheadings", "delimiter"),
    ('xtitle("{bf:Fruit share}")', 'xtitle("Fruit share", size(small))'),
    ('clay = "Clay"', 'early = "Clay"'),
    ("xline(0)", "xline(0) transform(log(@))"),
])
def test_matrix_plot_refusal_keeps_previous_graph(tmp_path, old, new):
    it = session(tmp_path)
    seed_matrix(it)
    it.exec_line(MATRIX_CALL)
    before = it.graph
    it.transcript.seek(0)
    it.transcript.truncate()
    with pytest.raises(Unsupported):
        it.exec_line(MATRIX_CALL.replace(old, new))
    assert it.graph is before and it.graphs["Graph"] is before
    assert it.transcript.getvalue() == ""


def test_complete_intervals_print_no_matrix_note(tmp_path):
    it = session(tmp_path)
    seed_matrix(it)
    it.matrices["orchard"].a[[0, 2], 0] = [0.015, 0.28]
    it.matrices["orchard"].a[0, 3] = -0.01
    it.exec_line(MATRIX_CALL)
    assert it.transcript.getvalue() == ""
    assert len(it.graph["plots"][0]["x"]) == 4


def test_matrix_bottom_title_edits_stay_with_the_current_graph(tmp_path):
    import xml.etree.ElementTree as ET

    it = session(tmp_path)
    append = "gr_edit .b2title.text.Arrpush "
    style = "gr_edit .b2title.style.editstyle size(small) editcopy"
    with pytest.raises(Unsupported):
        it.exec_line(style)
    seed_matrix(it)
    it.exec_line(MATRIX_CALL)
    it.exec_line(append + "First & only < here ]]>")
    it.exec_line("graph copy Snapshot")
    it.exec_line(style)
    it.exec_line(append + "Second line")
    with pytest.raises(Unsupported):
        it.exec_line("gr_edit .b2title.style.editstyle size(large) editcopy")
    with pytest.raises(Unsupported):
        it.exec_line("gr_edit .b1title.text.Arrpush Different object")

    it.exec_line("graph export snapshot.svg, name(Snapshot)")
    it.exec_line("graph export edited.svg")
    it.exec_line(MATRIX_CALL)
    it.exec_line("graph export fresh.svg")

    def titles(path):
        root = ET.parse(tmp_path / path).getroot()
        return [(node.text, node.get("font-size")) for node in root if node.get("font-size")]

    # The x-axis title keeps the default size (no attribute); the bottom title is 8, or 7 after size(small).
    assert titles("snapshot.svg") == [("First & only < here ]]>", "8")]
    assert titles("edited.svg") == [("First & only < here ]]>", "7"), ("Second line", "7")]
    assert titles("fresh.svg") == []


MATRIX_PANELS = MATRIX_CALL.replace(
    "matrix(orchard[,2]) ||,", 'matrix(orchard[,2]), bylabel("East field") || matrix(ridge[,2]), bylabel(Ridge) ||,')
THREE_MATRIX_PANELS = MATRIX_PANELS.replace("bylabel(Ridge) ||,", "bylabel(Ridge) || matrix(hill[,2]), bylabel(Hill) ||,")


def test_matrix_panel_footer_and_canvas_survive_export(tmp_path):
    import struct
    import xml.etree.ElementTree as ET

    it = session(tmp_path)
    seed_matrix(it)
    it.exec_line("matrix ridge = orchard")
    it.matrices["ridge"].a[:, 1] += 0.08
    it.exec_line(MATRIX_PANELS)
    it.exec_line("graph copy Before")
    it.transcript.seek(0)
    it.transcript.truncate()
    it.exec_line("gr_edit .b2title.style.editstyle size(small) editcopy")
    it.exec_line("gr_edit .b2title.text.Arrpush Survey sample")
    assert it.transcript.getvalue() == ""
    it.exec_line("graph export before.svg, name(Before)")
    it.exec_line("graph export after.svg")
    it.exec_line("graph export after.png")

    before, after = [ET.parse(tmp_path / f"{state}.svg").getroot() for state in ("before", "after")]
    assert before.get("width") == after.get("width")
    assert int(after.get("height")) - int(before.get("height")) == 18
    assert all(a.attrib == b.attrib and a.text == b.text for a, b in zip(before, list(after)[:-1], strict=True))
    assert after[-1].text == "Survey sample" and after[-1].get("font-size") == "7"
    assert [e.text for e in after if e.text in ("East field", "Ridge", "Fruit share")] == [
        "East field", "Ridge", "Fruit share"]
    png = (tmp_path / "after.png").read_bytes()
    assert struct.unpack(">II", png[16:24]) == (3 * int(after.get("width")), 3 * int(after.get("height")))


def test_matrix_panels_refuse_different_category_order_without_replacing_current_graph(tmp_path):
    it = session(tmp_path)
    seed_matrix(it)
    it.exec_line(MATRIX_CALL)
    before = it.graph
    it.exec_line("matrix ridge = orchard")
    it.matrices["ridge"].rn[:2] = it.matrices["ridge"].rn[:2][::-1]
    it.transcript.seek(0)
    it.transcript.truncate()
    with pytest.raises(Unsupported, match="same ordered coefficient and equation names"):
        it.exec_line(MATRIX_PANELS)
    assert it.graph is before and it.graphs["Graph"] is before
    assert it.transcript.getvalue() == ""


def test_three_matrix_panels_include_third_panel_in_shared_axis(tmp_path):
    it = session(tmp_path)
    seed_matrix(it)
    it.exec_line("matrix ridge = orchard")
    it.exec_line("matrix hill = orchard")
    it.matrices["hill"].a[3, 0] = 0.61
    it.exec_line(THREE_MATRIX_PANELS + " byopts(cols(3))")

    graph = it.graph
    assert [panel["panel_label"] for panel in graph["children"]] == ["East field", "Ridge", "Hill"]
    assert [panel["xscale"]["range"] for panel in graph["children"]] == [(-0.37, 0.61)] * 3
    axis_title, = [shape for shape in G._layout(graph) if shape[0] == "text" and shape[3] == "Fruit share"]
    assert axis_title[1] == graph["width"] / 2


def test_three_matrix_panels_draw_explicit_dashes_at_the_default_reference_positions(tmp_path):
    it = session(tmp_path)
    seed_matrix(it)
    it.exec_line("matrix ridge = orchard")
    it.exec_line("matrix hill = orchard")
    call = THREE_MATRIX_PANELS + " byopts(cols(3))"

    def layout(option):
        it.exec_line(call.replace("xline(0)", option))
        shapes = G._layout(it.graph)
        refs = [shape for shape in shapes if shape[0] == "line" and shape[-1] == ("ref", "x", 0)]
        return refs, [shape for shape in shapes if shape not in refs]

    solid, other = layout("xline(0)")
    assert len(solid) == 3
    assert layout("xline(0, lcolor(black))") == (solid, other)
    dashed, dashed_other = layout("xline(0, lpattern(-) lcolor(black))")
    assert dashed_other == other
    assert {shape[1] for shape in dashed} == {shape[1] for shape in solid}
    for _, x, bottom, _, top, *style in solid:
        segments = [(y0, y1) for _, x0, y0, x1, y1, *dash_style in dashed
                    if x0 == x1 == x and dash_style == style]
        assert len(segments) > 2 and segments[0][0] == bottom
        assert all(0 < end - start <= 5 and end <= top for start, end in segments)
        assert all(next_start - end == 3 for (_, end), (next_start, _) in zip(segments, segments[1:]))


@pytest.mark.parametrize(("call", "message"), [
    (MATRIX_PANELS + " byopts(cols(3))", "require two columns"),
    (THREE_MATRIX_PANELS, r"requires cols\(3\)"),
    (THREE_MATRIX_PANELS + " byopts(cols(2))", r"requires cols\(3\)"),
    (THREE_MATRIX_PANELS + " byopts(cols(3) xrescale)", "option xrescale not allowed"),
    (THREE_MATRIX_PANELS.replace("bylabel(Hill) ||,", "bylabel(Hill) || matrix(hill[,2]), bylabel(West) ||,")
     + " byopts(cols(4))", "require two or three bylabel"),
    (THREE_MATRIX_PANELS + " byopts(cols(3))", "same ordered coefficient and equation names"),
])
def test_three_matrix_panel_refusals_preserve_current_graph(tmp_path, call, message):
    it = session(tmp_path)
    seed_matrix(it)
    it.exec_line(MATRIX_CALL)
    before = it.graph
    it.exec_line("matrix ridge = orchard")
    it.exec_line("matrix hill = orchard")
    it.matrices["hill"].rn[:2] = it.matrices["hill"].rn[:2][::-1]
    it.transcript.seek(0)
    it.transcript.truncate()

    with pytest.raises(Unsupported, match=message):
        it.exec_line(call)
    assert it.graph is before and it.graphs["Graph"] is before
    assert it.transcript.getvalue() == ""
