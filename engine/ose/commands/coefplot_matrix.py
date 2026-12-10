"""Horizontal coefficient plots of row-striped result matrices."""

import math
import re
from itertools import groupby

import numpy as np

from .. import missing as M
from ..errors import StataError, Unsupported
from ..fmt import gnum
from ..syntax import opt_lookup, parse_options, split_top, unquote
from .matrix import stored
from .twoway import _axis_scale, _numlist

SELECTOR = re.compile(r"matrix\s*\(\s*([A-Za-z_][A-Za-z_0-9]*)\s*\[\s*,\s*([1-9][0-9]*)\s*\]\s*\)\s*(?:\|\|\s*)?", re.I)
COEF_LABEL = re.compile(r'([A-Za-z_]\w*)\s*=\s*"([^"]+)"\s*')
EQUATION_LABEL = re.compile(r'"([^"]+)"\s*')
BLUE, INK, HAIR = "#2d4f93", "#151518", "#cfd1d6"
PANEL_WIDTH = 336
PANEL_STRIP = "#eff0ec"
PANEL_TITLE_SIZE = 12
COMPACT_LANE = 240
COMPACT_LABEL_SIZE = 13
COMPACT_SHEET = PANEL_STRIP
COMPACT_STRIP = "#e2e3df"


def _options(text, spec):
    try:
        return opt_lookup(parse_options(text), spec)
    except StataError as exc:
        raise Unsupported(f"coefplot matrix: {exc}") from None


def _plain_label(text):
    text = unquote(text)
    match = re.fullmatch(r"\{bf:([^{}]+)\}", text)
    if match:
        text = match[1]
    if not text or re.search(r"[{}\x00-\x1f]", text):
        raise Unsupported("coefplot matrix label markup")
    return text


def _labels(text, pattern, option):
    labels, style = split_top(text.strip())
    labels = labels.strip()
    pairs = []
    pos = 0
    while pos < len(labels):
        match = pattern.match(labels, pos)
        if match is None:
            raise Unsupported(f"coefplot matrix {option}() syntax")
        pairs.append(match.groups())
        pos = match.end()
    if option == "coeflabels":
        if style is not None:
            _options(style, "LABSize()")
    elif style is None or style.strip().lower() != "asheadings":
        raise Unsupported("coefplot matrix eqlabels() requires asheadings")
    return pairs


def _ticks(text, option):
    values = _numlist(text, f"coefplot matrix {option}()", expand=True)
    if values is None or len(values) > 50 or any(abs(v) > M.MAXDOUBLE for v in values):
        raise Unsupported(f"coefplot matrix {option}() requires a short numeric tick list")
    return sorted(set(values))


def _axis_options(opts):
    ticks = _ticks(opts["xlabel"], "xlabel") if "xlabel" in opts else []
    minor = _ticks(opts["xtick"], "xtick") if "xtick" in opts else []
    refs = []
    dashed_reference = False
    if "xline" in opts:
        value, style = split_top(opts["xline"])
        refs = _ticks(value, "xline")
        if len(refs) != 1:
            raise Unsupported("coefplot matrix xline() requires one number")
        if style is not None:
            line_opts = _options(style, "LPATtern() LCOLor()")
            dashed_reference = unquote(line_opts.get("lpattern", "")).strip() == "-"
    return ticks, minor, refs, dashed_reference


def _look_options(opts):
    columns = None
    if "byopts" in opts:
        style = _options(opts["byopts"], "GRAPHRegion() COLS()")
        if "graphregion" in style:
            _options(style["graphregion"], "COLor()")
        if "cols" in style and not re.fullmatch(r"[1-9]\d*", style["cols"].strip()):
            raise Unsupported("coefplot matrix byopts(cols())")
        if "cols" in style:
            columns = style["cols"].strip()
    if "subtitle" in opts:
        text, style = split_top(opts["subtitle"])
        if text.strip() or style is None:
            raise Unsupported("coefplot matrix subtitle() text")
        _options(style, "FColor()")
    if "scale" in opts:
        scale = opts["scale"].strip()
        if not re.fullmatch(r"(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)", scale) or not 0 < float(scale) < math.inf:
            raise Unsupported("coefplot matrix scale()")
    return columns


def _global_options(tail):
    opts = _options(tail, "CI() KEEP() XLAbel() XTICk() XLIne() COEFLabels() EQLabels() BYOPts() "
                          "SUBtitle() SCAle() XTItle()")
    if opts.get("keep", "").strip() != "*:":
        raise Unsupported("coefplot matrix requires keep(*:)")
    bounds = re.fullmatch(r"\(\s*([1-9][0-9]*)\s+([1-9][0-9]*)\s*\)", opts.get("ci", "").strip())
    if bounds is None:
        raise Unsupported("coefplot matrix ci() requires one pair of interval columns")
    return opts, bounds.groups()


def _value_range(values):
    lo, hi = float(min(values)), float(max(values))
    if not math.isfinite((hi - lo) * 1.1):
        raise Unsupported("coefplot matrix value range exceeds the graph axis")
    return lo, hi


def _panel(m, name, indices, opts):
    if any(len(s) > len(str(m.a.shape[1])) for s in indices):
        raise Unsupported("coefplot matrix column outside the matrix")
    cols = [int(s) - 1 for s in indices]
    if len(set(cols)) != 3 or max(cols) >= m.a.shape[1]:
        raise Unsupported("coefplot matrix requires three distinct columns within the matrix")
    n = m.a.shape[0]
    if not n or m.rn is None or m.re is None or len(m.rn) != n or len(m.re) != n or len(set(m.rn)) != n:
        raise Unsupported("coefplot matrix requires unique coefficient names and an equation for each row")

    equations = [(eq, len(list(rows))) for eq, rows in groupby(m.re)]
    if len({eq for eq, _ in equations}) != len(equations):
        raise Unsupported("coefplot matrix requires contiguous equation rows")
    if "coeflabels" not in opts or "eqlabels" not in opts:
        raise Unsupported("coefplot matrix requires coeflabels() and eqlabels()")
    labels = _labels(opts["coeflabels"], COEF_LABEL, "coeflabels")
    headings = _labels(opts["eqlabels"], EQUATION_LABEL, "eqlabels")
    row_label = {key: _plain_label(value) for key, value in labels}
    if len(labels) != n or row_label.keys() != set(m.rn) or len(headings) != len(equations):
        raise Unsupported("coefplot matrix labels must cover the rows and equations exactly")

    est, lo, hi = m.a[:, cols].T
    return draw_panel(name, m.rn, m.re, est, lo, hi, row_label,
                      [_plain_label(heading) for heading, in headings], opts)


def draw_panel(name, names, groups, est, lo, hi, labels, headings, opts, *, references=None):
    """Lay out labelled rows. Stored estimates mark references explicitly."""
    if not np.isfinite(est).all() or M.is_missing(est).any():
        raise Unsupported("coefplot matrix requires finite, nonmissing point estimates")
    if not (np.isfinite(lo).all() and np.isfinite(hi).all()):
        raise Unsupported("coefplot matrix interval bounds must be numbers or matrix missing values")
    has_bounds = ~(M.is_missing(lo) | M.is_missing(hi))
    if np.any(lo[has_bounds] > hi[has_bounds]):
        raise Unsupported("coefplot matrix lower interval end exceeds upper end")

    equations = [(key, len(list(rows))) for key, rows in groupby(groups)]
    row_ticks, group_ticks = [], []
    n = len(names)
    y = n + len(equations)
    for (_, count), heading in zip(equations, headings):
        group_ticks.append((y, heading))
        for key in names[len(row_ticks):len(row_ticks) + count]:
            y -= 1
            row_ticks.append((y, labels[key]))
        y -= 1
    at = np.array([v for v, _ in row_ticks])
    ticks, minor, refs, dashed_reference = _axis_options(opts)
    xtitle = ""
    if "xtitle" in opts:
        text, style = split_top(opts["xtitle"])
        if style is not None:
            raise Unsupported("coefplot matrix xtitle() options")
        xtitle = _plain_label(text)
    axis_values = ticks + minor
    value_range = _value_range([*est, *lo[has_bounds], *hi[has_bounds], *axis_values, *refs])
    xscale = _axis_scale("", "x")
    if axis_values:
        xscale["range"] = (min(axis_values), max(axis_values))
    if references is None:
        reference = (est == 0) & M.is_missing(lo) & M.is_missing(hi)
        intervals = has_bounds
        marker = BLUE
        series = [{"x": est, "y": at, "color": BLUE, "hollow": reference}]
    else:
        reference = references
        intervals = has_bounds & ~reference
        marker = INK
        series = [{"x": est[~reference], "y": at[~reference], "color": BLUE},
                  {"x": est[reference], "y": at[reference], "color": INK, "hollow": reference[reference]}]
    plots = [
        {"type": "rcap", "x": at[intervals], "y1": lo[intervals], "y2": hi[intervals],
         "horizontal": True, "color": BLUE},
        {"type": "scatter", "series": series},
    ]
    g = {"kind": "twoway", "source": "coefplot", "plots": plots,
         "xscale": xscale, "yscale": _axis_scale("", "y") | {"range": (1, group_ticks[0][0])},
         "xlab": xtitle, "ylab": "", "title": "", "yticks": row_ticks,
         "xminor": [v for v in minor if v not in ticks], "refs": [("x", v) for v in refs],
         "category_headings": group_ticks, "category_rule_color": HAIR, "reference_color": INK,
         "reference_marker": marker if reference.any() else None}
    if dashed_reference:
        g["dashed_x_reference"] = True
    if ticks:
        g["xticks"] = [(v, gnum(v, 9)) for v in ticks]
    note = f"({name}: CI1 missing for some coefficients)" if not has_bounds.all() else None
    return g, note, value_range


def build(it, rest):
    head, tail = split_top(rest)
    selector = SELECTOR.fullmatch(head.strip())
    if selector is None or tail is None:
        raise Unsupported("coefplot matrix requires one plot of matrix(NAME[,column])")
    opts, bounds = _global_options(tail)
    _look_options(opts)
    name, column = selector.groups()
    graph, note, _ = _panel(stored(it, name), name, (column, *bounds), opts)
    return graph, (note,) if note else ()


def build_panels(it, segments):
    """Draw two or three titled panels on identical category stripes and one horizontal scale."""
    count = len(segments) - 1
    head, tail = split_top(segments[-1])
    if count not in (2, 3) or head.strip() or tail is None:
        raise Unsupported("coefplot matrix panels require two or three bylabel() panels followed by ||, options")
    opts, bounds = _global_options(tail)
    columns = _look_options(opts)
    if count == 2 and columns not in (None, "2"):
        raise Unsupported("coefplot matrix panels require two columns")
    if count == 3 and columns != "3":
        raise Unsupported("coefplot matrix three-panel layout requires cols(3)")

    panels, matrices, notes, limits = [], [], [], []
    for segment in segments[:-1]:
        head, tail = split_top(segment)
        selector = SELECTOR.fullmatch(head.strip())
        label = _options(tail or "", "BYLabel()").get("bylabel")
        if selector is None or label is None:
            raise Unsupported("coefplot matrix panel requires matrix(NAME[,column]) and bylabel()")
        name, column = selector.groups()
        matrix = stored(it, name)
        panel, note, value_range = _panel(matrix, name, (column, *bounds), opts)
        panel["panel_label"] = _plain_label(label)
        panels.append(panel)
        matrices.append(matrix)
        limits.extend(value_range)
        if note:
            notes.append(note)
    first = matrices[0]
    if any(tuple(matrix.rn) != tuple(first.rn) or tuple(matrix.re) != tuple(first.re) for matrix in matrices[1:]):
        raise Unsupported("coefplot matrix panels require the same ordered coefficient and equation names")

    return pack_panels(panels, limits), notes


def pack_panels(panels, limits, *, columns=None):
    common = _value_range(limits)
    for panel in panels:
        panel["xscale"]["range"] = common
    x_title = panels[0]["xlab"]
    for panel in panels:
        panel["xlab"] = ""
    graph = {"kind": "matrix_panels", "children": panels, "xlab": x_title, "width": len(panels) * PANEL_WIDTH}
    if columns is None:
        return graph
    bands = [panels[i:i + columns] for i in range(0, len(panels), columns)]
    # A shared gutter implies that every panel in its band owns those rows.
    # For differing row lists keep the labels with their individual panels.
    shared = all(panel["yticks"] == band[0]["yticks"] and
                 panel["category_headings"] == band[0]["category_headings"]
                 for band in bands for panel in band)
    stripes = [panel["yticks"] + panel["category_headings"] for panel in panels]
    gutter = 24 + math.ceil(max(len(label) for stripe in stripes for _, label in stripe) * COMPACT_LABEL_SIZE * 0.58)
    slots = max(len(stripe) for stripe in stripes)
    band_height = 84 + 19 * slots
    gutters = 1 if shared else columns
    graph.update(bands=bands, shared_labels=shared, gutter=gutter, slots=slots, band_height=band_height,
                 width=columns * COMPACT_LANE + gutters * gutter, height=len(bands) * band_height + 48)
    return graph


def _compact_layout(graph):
    from .graph import B, R, _bottom_title_shapes, _canvas_height, _scale
    from .twoway import layout as panel_layout

    width, height = graph["width"], _canvas_height(graph)
    # Keep the panels and axis title fixed from the top of the exported sheet.
    extra = height - graph["height"]
    shapes = [("rect", 0, 0, width, height, COMPACT_SHEET, None, False)]
    if any(panel["reference_marker"] for panel in graph["children"]):
        shapes.append(("ring", 21, height - 17, 3.2, COMPACT_SHEET, INK, 1.2))
        shapes.append(("text", 32, height - 21, "Reference level", "l", 12))
    gutter, band_height = graph["gutter"], graph["band_height"]
    for row, band in enumerate(graph["bands"]):
        y = height - 30 - (row + 1) * band_height
        for col, source in enumerate(band):
            show_labels = not graph["shared_labels"] or col == 0
            left = gutter if show_labels else 0
            plot_x = col * COMPACT_LANE + gutter * (1 if graph["shared_labels"] else col + 1)
            x = plot_x - left
            right = left + COMPACT_LANE - R
            title = source["panel_label"]
            if len(title) * PANEL_TITLE_SIZE * 0.75 > right - left - 12:
                raise Unsupported("coefplot matrix bylabel() exceeds the title strip")
            top = band_height - 3
            strip = [(left, top - 20), (right, top - 20), (right, top), (left, top)]
            shapes.append(("fill", [(x + a, y + b) for a, b in strip], COMPACT_STRIP, None))
            shapes.append(("text", x + (left + right) / 2, y + top - 14, title, "c", PANEL_TITLE_SIZE, None, True))
            panel = source.copy()
            top_slot = source["category_headings"][0][0]
            panel["yscale"] = source["yscale"] | {"range": (1 - (graph["slots"] - top_slot), top_slot)}
            shapes.extend(_scale(shape, x, y, 1, 1) for shape in panel_layout(
                panel, top_extra=12, frame=(left + COMPACT_LANE, band_height, left),
                label_size=COMPACT_LABEL_SIZE, sheet=COMPACT_SHEET))
    if graph["xlab"]:
        shapes.append(("text", (gutter + width - R) / 2, B - 15 + extra, graph["xlab"], "c", 15, None, True))
    shapes.extend(_bottom_title_shapes(graph, width, extra))
    return shapes


def layout(graph):
    from .graph import BOTTOM_TITLE_STEP, H_PT, _bottom_title_shapes, _scale
    from .twoway import layout as panel_layout

    if "bands" in graph:
        return _compact_layout(graph)
    extra = BOTTOM_TITLE_STEP * len(graph.get("b2title_lines", ()))
    top_extra = 18 if any(panel["reference_marker"] for panel in graph["children"]) else 9
    shapes = []
    for i, panel in enumerate(graph["children"]):
        x = i * PANEL_WIDTH
        left, right = x + 10, x + PANEL_WIDTH - 16
        bottom, top = H_PT - 20 + extra, H_PT - 2 + extra
        title = panel["panel_label"]
        if len(title) * PANEL_TITLE_SIZE * 0.75 > right - left - 12:
            raise Unsupported("coefplot matrix bylabel() exceeds the title strip")
        strip = [(left, bottom), (right, bottom), (right, top), (left, top)]
        shapes.append(("fill", strip, PANEL_STRIP, None))
        shapes.append(("text", (left + right) / 2, bottom + 5, title, "c", PANEL_TITLE_SIZE))
        shapes.extend(_scale(shape, x, extra, 1, 1)
                      for shape in panel_layout(panel, width=PANEL_WIDTH, top_extra=top_extra))
    if graph["xlab"]:
        # Same rule as the single-panel plot: the axis title keeps its size.
        shapes.append(("text", graph["width"] / 2, 8 + extra, graph["xlab"], "c"))
    shapes.extend(_bottom_title_shapes(graph, graph["width"], extra))
    return shapes
