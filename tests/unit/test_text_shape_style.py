"""Text shapes carry a point size at index 5 and a colour at index 6, and every writer reads both.

The session drawing style puts the heading colour in the seventh slot, so a reader that took it from the
sixth would draw a colour name as a size and a size as a fill. Plain style paints a black heading, which
cannot tell a right read from a swapped one: these tests use a red heading.
"""
import io
import struct
import sys
import zlib
from dataclasses import replace
from pathlib import Path
from xml.etree import ElementTree as ET

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ose import commands  # noqa: E402,F401
from ose.commands import figure, graph  # noqa: E402
from ose.errors import Unsupported  # noqa: E402
from ose.interp import Interp  # noqa: E402

import test_coefplot as coefplot_tests  # noqa: E402

SVG = "{http://www.w3.org/2000/svg}"
RED = "#fa0000"
RED_PDF = "0.980 0.000 0.000"
# Uncoloured text keeps the writers' original "0 0 0" so PDFs without a styled heading do not change bytes.
BLACK_PDF = "0 0 0"


def pixels(png):
    """Width, height and the RGB triples of a PNG written by figure.Canvas (filter 0, 8-bit RGB)."""
    width, height = struct.unpack(">II", png[16:24])
    data = bytearray()
    at = 8
    while at < len(png):
        size, kind = struct.unpack(">I4s", png[at:at + 8])
        if kind == b"IDAT":
            data += png[at + 8:at + 8 + size]
        at += 12 + size
    raw = zlib.decompress(bytes(data))
    stride = 1 + 3 * width
    rows = [raw[i * stride + 1:(i + 1) * stride] for i in range(height)]
    assert all(raw[i * stride] == 0 for i in range(height))
    return width, height, [[tuple(r[j:j + 3]) for j in range(0, len(r), 3)] for r in rows]


def count_color(png, color):
    return sum(row.count(color) for row in pixels(png)[2])


def text_shape(size, color):
    return ("text", 100.0, 100.0, "Heading", "c", size, color)


CASES = [(11, RED), (None, RED), (11, None), (None, None)]


@pytest.mark.parametrize("size, color", CASES)
def test_svg_pdf_and_eps_read_size_at_5_and_colour_at_6(size, color):
    shapes = [text_shape(size, color)]
    svg = ET.fromstring(graph._svg(shapes))[0]
    assert svg.get("font-size") == ("11" if size else None)
    assert svg.get("fill") == color

    pdf = graph._pdf(shapes).decode("latin-1")
    assert f"{RED_PDF if color else BLACK_PDF} rg BT /F1 {11 if size else 8} Tf" in pdf
    assert (RED_PDF in pdf) == bool(color)

    eps = figure.eps(shapes, graph.W_PT, graph.H_PT).decode("latin-1")
    assert (f"{RED_PDF} rgb" in eps) == bool(color)
    assert ("0.000 0.000 0.000 rgb" in eps) is False
    assert ("0 0 0 rgb 100.00 100.00 m" in eps) == (not color)
    assert ("/Helvetica findfont 11 scalefont" in eps) == bool(size)


def test_bitmap_raster_reads_size_and_colour():
    def draw(size, color):
        return figure.raster([text_shape(size, color)], graph.W_PT, graph.H_PT).png()

    # None means 8 and None means black: the same pixels as the explicit values and as the five-item shape.
    assert draw(None, None) == draw(8, "#000000")
    assert draw(None, None) == figure.raster([("text", 100.0, 100.0, "Heading", "c")], graph.W_PT, graph.H_PT).png()
    coloured, plain = draw(None, RED), draw(None, None)
    assert count_color(coloured, (250, 0, 0)) > 0 and count_color(coloured, (0, 0, 0)) == 0
    assert count_color(plain, (250, 0, 0)) == 0
    # A larger size paints more of the same colour; the colour is not read as a size.
    assert count_color(draw(16, RED), (250, 0, 0)) > 2 * count_color(coloured, (250, 0, 0))


def test_installed_font_raster_reads_size_and_colour(tmp_path):
    font_module = pytest.importorskip("PIL.ImageFont")
    family = next((family for family in ("DejaVu Sans", "Liberation Sans", "Arial")
                   if graph._installed_font(font_module, family) is not None), None)
    if family is None:
        pytest.skip("no supported system sans installed")

    def draw(size, color):
        return graph._raster([text_shape(size, color)], graph.W_PT, graph.H_PT, family).png()

    assert draw(None, None) == draw(8, "#000000")
    small, large = draw(None, RED), draw(16, RED)
    # Anti-aliasing blends the edges, so look for pure red in the glyph cores and for the ink extent.
    assert count_color(small, (250, 0, 0)) > 0
    assert count_color(large, (250, 0, 0)) > 2 * count_color(small, (250, 0, 0))

    def ink_rows(png):
        _, _, rows = pixels(png)
        return sum(1 for row in rows if any(p != (255, 255, 255) for p in row))

    assert ink_rows(large) > 1.5 * ink_rows(small)


def edited_combination(tmp_path, *, heading=RED):
    """Plain style with a red heading on a combined graph whose children had their b2title edited."""
    it = coefplot_tests.session(tmp_path)
    coefplot_tests.seed_matrix(it)
    it.exec_line("grstyle init")
    it.exec_line("grstyle set plain")
    it.grstyle = replace(it.grstyle, heading=heading)
    it.exec_line(coefplot_tests.MATRIX_CALL)
    it.exec_line("gr_edit .b2title.style.editstyle size(small) editcopy")
    it.exec_line("gr_edit .b2title.text.Arrpush Survey sample")
    it.exec_line("graph copy Edited")
    it.exec_line('graph combine Edited Edited, title("Both fields")')
    return it


def test_heading_keeps_size_and_colour_when_gr_edit_resized_the_b2title(tmp_path):
    it = edited_combination(tmp_path)
    shapes = graph._layout(it.graph, default_style=it.grstyle)
    heading = [s for s in shapes if s[0] == "text" and s[3] == "Both fields"]
    notes = [s for s in shapes if s[0] == "text" and s[3] == "Survey sample"]
    # The heading keeps its default size and its colour; the edited bottom title keeps its size, scaled
    # with the panel, and no colour of its own.
    assert [s[5:] for s in heading] == [(None, RED)]
    assert len(notes) == 2 and all(s[5] == pytest.approx(7 * 0.5) and len(s) == 6 for s in notes)

    for kind in ("svg", "pdf", "eps", "png"):
        it.exec_line(f"graph export out.{kind}")
    root = ET.parse(tmp_path / "out.svg").getroot()
    svg_heading = next(e for e in root.iter(SVG + "text") if e.text == "Both fields")
    assert svg_heading.get("fill") == RED and svg_heading.get("font-size") is None
    svg_notes = [e for e in root.iter(SVG + "text") if e.text == "Survey sample"]
    assert [e.get("font-size") for e in svg_notes] == ["3.5", "3.5"] and all(e.get("fill") is None for e in svg_notes)

    pdf = (tmp_path / "out.pdf").read_bytes().decode("latin-1")
    assert pdf.count(f"{RED_PDF} rg BT /F1 8 Tf") == 1 and pdf.count("/F1 3.5 Tf") == 2
    eps = (tmp_path / "out.eps").read_bytes().decode("latin-1")
    assert eps.count(f"{RED_PDF} rgb") == 1 and eps.count("3.5 scalefont") == 2
    assert count_color((tmp_path / "out.png").read_bytes(), (250, 0, 0)) > 0


def test_plain_style_without_a_red_heading_keeps_the_black_default(tmp_path):
    it = edited_combination(tmp_path, heading=figure.BLACK)
    for kind in ("svg", "pdf", "eps"):
        it.exec_line(f"graph export out.{kind}")
    assert RED not in (tmp_path / "out.svg").read_text()
    assert RED_PDF not in (tmp_path / "out.pdf").read_bytes().decode("latin-1")
    assert RED_PDF not in (tmp_path / "out.eps").read_bytes().decode("latin-1")


def test_scaled_panel_text_without_a_size_stays_without_one():
    shape = ("text", 10.0, 20.0, "Heading", "c", None, RED)
    scaled = graph._scale(shape, 5.0, 6.0, 0.5, 0.25)
    assert scaled == ("text", 10.0 * 0.5 + 5.0, 20.0 * 0.25 + 6.0, "Heading", "c", None, RED)
    sized = graph._scale(("text", 10.0, 20.0, "Note", "c", 7), 0.0, 0.0, 0.5, 0.25)
    assert sized[5] == pytest.approx(7 * 0.25) and len(sized) == 6


def twoway_session(tmp_path):
    it = Interp(cwd=str(tmp_path), out=io.StringIO())
    for line in ("set obs 6", "gen double x = _n", "gen double a = x if inlist(x, 1, 4)",
                 "gen double b = x + 1 if inlist(x, 2, 5)"):
        it.exec_line(line)
    it.exec_line("grstyle init")
    it.exec_line("grstyle set plain")
    it.grstyle = replace(it.grstyle, plot_fill="#eeeeee", plot_frame="#445566")
    return it


def axes(shapes):
    bottom = next(s for s in shapes if s[0] == "line" and s[-1] is None and s[5] is None
                  and s[2] == s[4] and s[3] - s[1] > 4)
    left = next(s for s in shapes if s[0] == "line" and s[-1] is None and s[5] is None
                and s[1] == s[3] and s[4] - s[2] > 4)
    return bottom[1], bottom[2], bottom[3], left[4]


def painted_box(shapes):
    fill = next(s for s in shapes if s[0] == "fill" and s[2] == "#eeeeee")
    xs, ys = [p[0] for p in fill[1]], [p[1] for p in fill[1]]
    return min(xs), min(ys), max(xs), max(ys)


def test_plain_plot_box_follows_a_legend_that_narrows_the_plot(tmp_path):
    it = twoway_session(tmp_path)
    it.exec_line('twoway (bar a x) (bar b x), legend(order(1 "First kind of series" 2 "Second"))')
    assert it.graph["bar_legend"]
    shapes = graph._layout(it.graph, default_style=it.grstyle)
    box = axes(shapes)
    assert box[2] < graph.W_PT - graph.R - 20  # the legend took room from the plot
    assert painted_box(shapes) == pytest.approx(box)
    frame = [s for s in shapes if s[0] == "line" and s[5] == "#445566"]
    assert len(frame) == 4
    assert {round(c, 2) for s in frame for c in (s[1], s[3])} == {round(box[0], 2), round(box[2], 2)}


def test_plain_grid_and_heading_follow_a_taller_canvas(tmp_path):
    it = coefplot_tests.session(tmp_path)
    coefplot_tests.seed_matrix(it)
    it.exec_line("grstyle init")
    it.exec_line("grstyle set plain")
    it.grstyle = replace(it.grstyle, plot_fill="#eeeeee")
    it.exec_line(coefplot_tests.MATRIX_CALL)
    it.exec_line("gr_edit .b2title.text.Arrpush Survey sample")
    height = graph._canvas_height(it.graph)
    assert height == graph.H_PT + graph.BOTTOM_TITLE_STEP
    shapes = graph._layout(it.graph, default_style=it.grstyle)
    assert shapes[0][0] == "fill" and shapes[0][3] == "background"
    assert max(p[1] for p in shapes[0][1]) == height and max(p[0] for p in shapes[0][1]) == graph.W_PT
    assert painted_box(shapes) == pytest.approx(axes(shapes))
    it.exec_line("graph export tall.svg")
    root = ET.parse(tmp_path / "tall.svg").getroot()
    assert root.get("height") == str(int(height))
    background = root[0]
    assert (background.get("y"), background.get("height")) == ("0.00", f"{height:.2f}")
    # The only canvas-sized shape that is not the background is a plot box, never the whole paper.
    assert root[0].get("fill") == "#ffffff"


def test_saved_plain_graph_is_refused_by_combine_not_misread(tmp_path):
    it = twoway_session(tmp_path)
    it.exec_line('twoway line a x, title("Saved")')
    it.exec_line('graph save "plain.gph", replace')
    with pytest.raises(Unsupported, match="could not read saved graph"):
        it.exec_line('graph combine "plain.gph" "plain.gph"')


def test_heading_stays_where_the_twoway_layout_put_the_title_on_a_taller_canvas(tmp_path):
    it = twoway_session(tmp_path)
    it.exec_line('twoway line a x, title("Tall")')
    it.graph["b2title_lines"] = ["Footer"]
    height = graph._canvas_height(it.graph)
    own_title = commands.twoway.layout(it.graph)[-1]
    assert own_title[3] == "Tall" and own_title[2] == height - 14
    shapes = graph._layout(it.graph, default_style=it.grstyle)
    title = shapes[-1]
    assert title[:5] == own_title[:5] and title[5:] == (None, it.grstyle.heading)
    unstyled = {key: value for key, value in it.graph.items() if key != "drawing_style"}
    assert graph._layout(unstyled, default_style=graph.DEFAULT_STYLE)[-1] == own_title


# Chain-tip kinds (rebase onto the grouped-panel and box-plot work).

def test_shared_legend_combine_paints_plain_canvas_under_the_legend(tmp_path):
    """grc1leg2 under plain style: one background over the finished canvas, drawn first; every
    other shape (legend, panels) is exactly the default-style drawing."""
    import test_grc1leg2 as grc

    def combined(style_lines):
        folder = tmp_path / str(len(style_lines))
        folder.mkdir()
        it = grc.session(folder)
        grc.panel(it, "A", 1)
        grc.panel(it, "B", 2)
        for line in style_lines:
            it.dispatch(line)
        it.dispatch('grc1leg2 "g_a" "g_b", ysize(5) xsize(6)')
        # The combined graph keeps the style it was made under, whatever the session holds at export.
        it.dispatch("grstyle init")
        return it, graph._layout(it.graph, default_style=graph.drawing_style(it))

    _, default = combined([])
    it, plain = combined(["grstyle init", "grstyle set plain"])
    width, height = graph._canvas_size(it.graph)
    assert (width, height) == (432, 360)
    assert plain[0] == ("fill", [(0, 0), (width, 0), (width, height), (0, height)], "#ffffff", "background")
    assert plain[1:] == default
    assert sum(s[0] == "fill" and len(s) > 3 and s[3] == "background" for s in plain) == 1


@pytest.mark.parametrize("kind", ["svg", "pdf", "eps", "png"])
def test_box_plot_untagged_fills_export_under_plain_style(tmp_path, kind):
    """graph box emits ("fill", pts, colour) with no tag. The SVG background check must not index
    past it, and plain style leaves the box drawing as it was."""
    import test_graph_box as box

    def export(style_lines, name):
        it = box.session(tmp_path)
        for line in style_lines:
            it.dispatch(line)
        it.dispatch(box.BOX)
        it.dispatch(f'graph export "{name}.{kind}", replace')
        return (tmp_path / f"{name}.{kind}").read_bytes()

    assert export(["grstyle init", "grstyle set plain"], "plain") == export([], "default")
