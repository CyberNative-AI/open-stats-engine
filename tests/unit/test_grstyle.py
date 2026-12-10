"""Session drawing state: compare an invented fit and the engine's exported drawing independently."""

from dataclasses import dataclass, replace
from copy import deepcopy
import io
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'engine'))

from ose import commands  # noqa: E402,F401
from ose.commands import graph  # noqa: E402
from ose.errors import Unsupported  # noqa: E402
from ose.interp import Interp  # noqa: E402


SVG = '{http://www.w3.org/2000/svg}'
TITLE = 'Fitted response'
LEFT, RIGHT = graph.L, graph.W_PT - graph.R
TOP, BOTTOM = graph.T, graph.H_PT - graph.B
DRAW = f'twoway line fitted x, title("{TITLE}")'
PLAIN = ('grstyle init', 'grstyle set plain')


@dataclass(frozen=True)
class Pair:
    dataset: dict
    estimates: dict
    margins: dict
    svg: bytes


def fitted(cwd, scheme=None):
    it = Interp(cwd=str(cwd), out=io.StringIO())
    if scheme is not None:
        it.exec_line(f'set scheme {scheme}')
    for line in (
        'set obs 5', 'gen double x = _n - 1', 'gen double y = x + 2',
        'replace y = 3 in 3', 'replace y = 7 in 4', 'replace y = 5 in 5',
        'regress y x', 'predict double fitted, xb', 'margins, at(x=(0 1 2 3 4))',
    ):
        it.exec_line(line)
    return it


def snapshot(values):
    return {name: value.tolist() if isinstance(value, np.ndarray) else deepcopy(value)
            for name, value in values.items()}


def export_pair(it, path, *, x_grid):
    flag = 'grid' if x_grid else 'nogrid'
    it.exec_line(f'{DRAW} xlabel(0 1 2 3 4, {flag})')
    it.exec_line(f'graph export "{path.name}", replace')
    dataset = {var.name: (var.type, var.data.tolist()) for var in it.ds.vars}
    # Include the public e() results and the vector and names behind _b[].
    estimates = snapshot({key: value for key, value in it.e.items()
                          if not key.startswith('_') or key in ('_b', '_colnames')})
    return Pair(dataset, estimates, snapshot(it.r), path.read_bytes())


def paint(node, property_name, default):
    declarations = {key.strip(): value for key, value in (
        rule.split(':', 1) for rule in node.get('style', '').split(';') if ':' in rule
    )}
    return declarations.get(property_name, node.get(property_name, default)).strip().lower()


def pale_neutral(color):
    named = {'lightgray': '#d3d3d3', 'lightgrey': '#d3d3d3', 'gainsboro': '#dcdcdc',
             'whitesmoke': '#f5f5f5', 'silver': '#c0c0c0'}
    color = named.get(color, color)
    if color.startswith('#') and len(color) in (4, 7):
        digits = color[1:]
        if len(digits) == 3:
            digits = ''.join(channel * 2 for channel in digits)
        rgb = bytes.fromhex(digits)
    elif color.startswith('rgb(') and color.endswith(')'):
        rgb = tuple(float(channel.strip()) for channel in color[4:-1].split(','))
    else:
        return False
    return len(rgb) == 3 and 190 <= min(rgb) <= max(rgb) <= 247 and max(rgb) - min(rgb) <= 8


def coordinates(node, *keys):
    return tuple(float(node.get(key, '0').removesuffix('px')) for key in keys)


def axis_marks(svg, axis):
    """Read interior grid strokes and short tick marks from the exported SVG."""
    if axis == 'x':
        along = ('x1', 'x2', 'y1', 'y2')
        first, last, low, high, tick_edge = LEFT, RIGHT, TOP, BOTTOM, BOTTOM
    else:
        along = ('y1', 'y2', 'x1', 'x2')
        first, last, low, high, tick_edge = TOP, BOTTOM, LEFT, RIGHT, LEFT

    ticks, grid = set(), []
    for line in svg.iter(SVG + 'line'):
        at, other, start, stop = coordinates(line, *along)
        stroke = paint(line, 'stroke', 'none')
        width = float(paint(line, 'stroke-width', '1').removesuffix('px'))
        if abs(at - other) > .02 or not first < at < last or stroke in ('none', 'transparent') or width <= 0:
            continue
        if float(paint(line, 'opacity', '1')) <= 0 or float(paint(line, 'stroke-opacity', '1')) <= 0:
            continue
        start, stop = sorted((start, stop))
        if stop - start <= 8 and min(abs(start - tick_edge), abs(stop - tick_edge)) <= .02:
            ticks.add(at)
        coverage = min(stop, high) - max(start, low)
        if coverage >= .7 * (high - low):
            grid.append((at, stroke, width))
    return ticks, grid


def canvas_is_white(svg):
    white = ('white', '#fff', '#ffffff', 'rgb(255,255,255)')
    if paint(svg, 'background-color', '').replace(' ', '') in white:
        return True
    size = coordinates(svg, 'width', 'height')
    for rect in svg.findall(SVG + 'rect'):
        rect_size = tuple(size[i] if rect.get(key) == '100%' else coordinates(rect, key)[0]
                          for i, key in enumerate(('width', 'height')))
        if (coordinates(rect, 'x', 'y') == (0, 0) and rect_size == size
                and paint(rect, 'fill', '').replace(' ', '') in white
                and float(paint(rect, 'opacity', '1')) == float(paint(rect, 'fill-opacity', '1')) == 1):
            return True
    return False


def curve(svg):
    return [tuple(map(float, node.get('points').replace(',', ' ').split()))
            for node in svg.iter(SVG + 'polyline')]


def check_pair(before, plain, *, x_grid, y_grid):
    failures = {name for name in ('dataset', 'estimates', 'margins')
                if getattr(before, name) != getattr(plain, name)}
    original, candidate = ET.fromstring(before.svg), ET.fromstring(plain.svg)
    original_curve = curve(original)
    if len(original_curve) != 1 or len(original_curve[0]) != 10 or original_curve != curve(candidate):
        failures.add('curve geometry')
    if not canvas_is_white(candidate):
        failures.add('white canvas')
    title = next((text for text in candidate.iter(SVG + 'text') if text.text == TITLE), None)
    if title is None or paint(title, 'fill', paint(candidate, 'fill', 'black')).replace(' ', '') not in (
        'black', '#000', '#000000', 'rgb(0,0,0)',
    ):
        failures.add('black title')
    for axis, enabled in (('x', x_grid), ('y', y_grid)):
        ticks, lines = axis_marks(candidate, axis)
        positions = {pos for pos, _, _ in lines}
        if enabled:
            correct = (bool(ticks) and positions == ticks and len(lines) == len(ticks)
                       and all(pale_neutral(color) and width <= 1.5 for _, color, width in lines))
        else:
            correct = not lines
        if not correct:
            failures.add(f'{axis} grid')
    return failures


def reference_plot(export, *, canvas, grid_color, x_grid=True, y_grid=True):
    """Paint the known validator controls over an actual baseline export."""
    svg = ET.fromstring(export)
    svg.insert(0, ET.Element(SVG + 'rect', width='100%', height='100%', fill=canvas))
    for axis, enabled in (('x', x_grid), ('y', y_grid)):
        if enabled:
            ticks, _ = axis_marks(svg, axis)
            for tick in sorted(ticks):
                x1, y1, x2, y2 = (tick, TOP, tick, BOTTOM) if axis == 'x' else (LEFT, tick, RIGHT, tick)
                svg.insert(1, ET.Element(SVG + 'line', x1=str(x1), y1=str(y1), x2=str(x2), y2=str(y2),
                                         stroke=grid_color, attrib={'stroke-width': '0.5'}))
    return ET.tostring(svg)


def test_pair_oracle_distinguishes_model_and_drawing_changes(tmp_path):
    export = export_pair(fitted(tmp_path), tmp_path / 'fit.svg', x_grid=False)
    before = replace(export, svg=reference_plot(export.svg, canvas='#e1e8ef', grid_color='#8b98a4'))
    plain = replace(export, svg=reference_plot(export.svg, canvas='white', grid_color='#dadada'))
    altered_slope = replace(plain, estimates={**plain.estimates, '_b': [1.125, 2.0]})
    missing_grid = replace(plain, svg=reference_plot(export.svg, canvas='white', grid_color='#dadada', x_grid=False))
    no_y_grid = replace(plain, svg=reference_plot(export.svg, canvas='white', grid_color='#dadada', y_grid=False))
    alternate_gray = replace(plain, svg=reference_plot(export.svg, canvas='white', grid_color='#f0f0f0'))
    colored_grid = replace(plain, svg=reference_plot(export.svg, canvas='white', grid_color='#cedcee'))

    assert not check_pair(before, plain, x_grid=True, y_grid=True)
    assert altered_slope.svg == plain.svg
    assert check_pair(before, altered_slope, x_grid=True, y_grid=True) == {'estimates'}
    assert check_pair(before, missing_grid, x_grid=True, y_grid=True) == {'x grid'}
    assert not check_pair(before, missing_grid, x_grid=False, y_grid=True)
    assert check_pair(before, plain, x_grid=False, y_grid=True) == {'x grid'}
    assert not check_pair(before, alternate_gray, x_grid=True, y_grid=True)
    assert check_pair(before, colored_grid, x_grid=True, y_grid=True) == {'x grid', 'y grid'}
    assert not check_pair(before, no_y_grid, x_grid=True, y_grid=False)
    assert check_pair(before, plain, x_grid=True, y_grid=False) == {'y grid'}


@pytest.mark.parametrize(('scheme', 'y_grid'), [('s2color', True), (None, False)])
def test_plain_preserves_live_results_and_base_y_grid(tmp_path, scheme, y_grid):
    it = fitted(tmp_path, scheme)
    before = export_pair(it, tmp_path / 'before.svg', x_grid=False)
    assert before.estimates['_colnames'] == ['x', '_cons']
    assert before.estimates['_b'] == pytest.approx([1, 2])
    assert before.margins['b'][0] == pytest.approx([2, 3, 4, 5, 6])
    assert before.dataset['y'][1] == [2, 3, 3, 7, 5]

    for line in PLAIN:
        it.exec_line(line)

    for x_grid in (False, True):
        plain = export_pair(it, tmp_path / f'plain-{x_grid}.svg', x_grid=x_grid)
        assert not (failures := check_pair(before, plain, x_grid=x_grid, y_grid=y_grid)), sorted(failures)

    original = ET.fromstring(before.svg)
    assert bool(axis_marks(original, 'y')[1]) == y_grid


@pytest.mark.parametrize('command', [
    'grstyle', 'grstyle set', 'grstyle set size', 'grstyle set color', 'grstyle set graphsize',
    'grstyle color', 'grstyle linepattern', 'grstyle yesno', 'grstyle clear', 'grstyle init, replace',
    'grstyle set plain grid', 'grstyle set plain, grid', 'grstyle set plain, horizontal',
    'grstyle set plain, nogrid', 'grstyle set plain, dotted', 'grstyle set plain, compact',
    'grstyle set plain extra', 'grstyle set plain,',
    'graph set', 'graph set window', 'graph set window fontface', 'graph set window fontface Arial',
    'graph set window fontface ""', 'graph set window fontface " "',
    'graph set window fontface "Arial" extra', 'graph set window fontface "Arial", replace',
    'graph set window fontsize 37', 'graph set print fontface "Arial"', 'graph set ps logo on',
])
@pytest.mark.parametrize('prefix', ['', 'capture '])
def test_unsupported_drawing_settings(tmp_path, command, prefix):
    it = Interp(cwd=str(tmp_path), out=io.StringIO())
    it.exec_line(PLAIN[0])
    with pytest.raises(Unsupported):
        it.exec_line(prefix + command)


@pytest.mark.parametrize('command', ['grstyle set', PLAIN[1], 'grstyle clear', 'grstyle color'])
def test_grstyle_requires_init(tmp_path, command):
    it = Interp(cwd=str(tmp_path), out=io.StringIO())
    with pytest.raises(Unsupported):
        it.exec_line('capture ' + command)
    assert not list(tmp_path.iterdir())


def test_grstyle_copies_the_scheme_and_writes_no_files(tmp_path):
    it = Interp(cwd=str(tmp_path), out=io.StringIO())
    it.exec_line('set scheme s2color')
    it.exec_line(PLAIN[0])
    it.exec_line('set scheme s1mono')
    it.exec_line(PLAIN[1])
    plain = graph.drawing_style(it)
    assert plain.y_grid
    assert plain.grid == plain.major_grid == plain.minor_grid == graph.PLAIN_GRID
    assert plain.background == '#ffffff'
    assert plain.heading == '#000000'
    assert plain.plot_fill is plain.plot_frame is None
    assert plain.text_box is plain.by_label_outline is plain.matrix_label_box is None
    it.exec_line(PLAIN[0])
    assert graph.drawing_style(it) == graph.DEFAULT_STYLE
    assert not list(tmp_path.iterdir())


def test_svg_fontface_is_a_quoted_family_with_fallback(tmp_path):
    it = fitted(tmp_path)
    face = "Type & Co's Serif"
    it.exec_line(f'graph set window fontface "{face}"')
    assert it.graph_fontface == face
    svg = ET.fromstring(export_pair(it, tmp_path / 'face.svg', x_grid=False).svg)
    assert svg.get('font-family') == "'Type & Co\\'s Serif', Helvetica, sans-serif"


def export_rasters(it, directory, stem):
    output = []
    for suffix in ('png', 'tif'):
        name = f'{stem}.{suffix}'
        it.exec_line(f'graph export "{name}"')
        output.append((directory / name).read_bytes())
    return output


def test_missing_font_keeps_builtin_raster_text(tmp_path, monkeypatch):
    monkeypatch.setattr(graph, '_font_directories', lambda: [tmp_path])
    it = fitted(tmp_path)
    it.exec_line(DRAW)
    original = export_rasters(it, tmp_path, 'builtin')
    it.exec_line('graph set window fontface "A family absent from this directory"')
    assert export_rasters(it, tmp_path, 'missing') == original


def test_installed_font_changes_raster_text_in_both_formats(tmp_path):
    image = pytest.importorskip('PIL.Image')
    font_module = pytest.importorskip('PIL.ImageFont')
    family = next((family for family in ('DejaVu Serif', 'Liberation Serif', 'Times New Roman')
                   if graph._installed_font(font_module, family) is not None), None)
    if family is None:
        pytest.skip('no supported system serif installed')
    it = fitted(tmp_path)
    it.exec_line(DRAW)
    original = export_rasters(it, tmp_path, 'builtin')
    it.exec_line(f'graph set window fontface "{family}"')
    png, tiff = export_rasters(it, tmp_path, 'system')
    assert png != original[0] and tiff != original[1]
    assert image.open(io.BytesIO(png)).tobytes() == image.open(io.BytesIO(tiff)).tobytes()


def test_graph_set_ps_logo_off_and_fontface_in_one_session(tmp_path):
    """`ps logo off` and `window fontface` share one `graph set` handler: both work, in either order."""
    for order in (('graph set ps logo off', 'graph set window fontface "Liberation Sans"'),
                  ('graph set window fontface "Liberation Sans"', 'graph set ps logo off')):
        it = Interp(cwd=str(tmp_path), out=io.StringIO())
        for line in order:
            it.exec_line(line)
        assert it.transcript.getvalue() == ''
        assert it.graph_fontface == 'Liberation Sans'
    # the logo setting records no state, and only its off form is accepted
    it = Interp(cwd=str(tmp_path), out=io.StringIO())
    it.exec_line('graph set ps logo off')
    assert getattr(it, 'graph_fontface', None) is None
    for bad in ('graph set ps logo on', 'graph set ps logo off extra',
                'graph set ps fontface "Arial"', 'graph set print logo off'):
        with pytest.raises(Unsupported, match='graph set'):
            it.exec_line(bad)
        with pytest.raises(Unsupported, match='graph set'):
            it.exec_line(f'capture {bad}')
