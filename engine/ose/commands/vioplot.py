"""Grouped violin plots in the single-variable, numeric over() form."""
import math
import re

import numpy as np

from .. import missing as M
from ..errors import StataError, Unsupported
from ..fmt import gnum
from ..interp import command
from ..kde import epanechnikov_kde
from ..syntax import parse_options, parse_standard, split_top, unquote
from . import figure, graph
from .summ import pctile


OPTIONS = ("over", "xlabel", "ytitle", "title", "ylabel", "xscale", "yscale", "density", "bar", "line")
HALF_WIDTH = 0.3
GRID_SIZE = 50


def _text(arg):
    text, suboptions = split_top(arg)
    if suboptions is not None:
        raise Unsupported("vioplot title suboptions")
    return unquote(text)


def _xlabel(arg, n):
    text, suboptions = split_top(arg)
    if suboptions is not None and suboptions.strip().lower() != "nogrid":
        raise Unsupported("vioplot xlabel suboptions other than nogrid")
    labels = {}
    while text.strip():
        match = re.match(r'\s*([0-9]+)\s+"([^"]*)"(?=\s|$)', text)
        if not match:
            raise Unsupported("vioplot xlabel requires positions with quoted labels")
        try:
            index = int(match[1])
        except ValueError:
            raise Unsupported("vioplot xlabel position is outside the numeric range") from None
        if index not in range(1, n + 1) or index in labels:
            raise Unsupported("vioplot xlabel positions must identify distinct groups")
        labels[index] = match[2]
        text = text[match.end():]
    return sorted(labels.items())


def _ylabel(arg):
    pieces = re.fullmatch(r"\s*([^()]+)\(([^()]+)\)([^()]+)\s*", arg)
    if not pieces:
        raise Unsupported("vioplot ylabel requires start(step)end")
    try:
        start, step, end = map(float, pieces.groups())
    except ValueError:
        raise Unsupported("vioplot ylabel requires numeric start(step)end") from None
    if not all(map(math.isfinite, (start, step, end))) or step <= 0 or end < start:
        raise Unsupported("vioplot ylabel requires a rising numeric sequence")
    count = (end - start) / step
    if not math.isfinite(count) or math.floor(count + 1e-10) >= 200:
        raise Unsupported("vioplot ylabel has too many ticks")
    return [start + step * i for i in range(math.floor(count + 1e-10) + 1)]


def _color(arg):
    opts = parse_options(arg)
    if set(opts) == {"color"} and isinstance(opts["color"], str):
        color = opts["color"].strip().lower()
        if color == "black":
            return figure.BLACK
        if re.fullmatch(r"gs(?:[0-9]|1[0-6])", color):
            gray = round(255 * int(color[2:]) / 16)
            return "#" + f"{gray:02x}" * 3
    raise Unsupported("vioplot plot styling requires color(black) or color(gs0–gs16)")


def _violin(sample):
    sample = np.sort(sample.astype(float))
    q1, median, q3 = (float(pctile(sample, p)) for p in (25, 50, 75))
    iqr = q3 - q1
    _, grid, density = epanechnikov_kde(sample, iqr, points=GRID_SIZE)
    span = float(np.ptp(density))
    if span == 0:
        raise Unsupported("vioplot with a constant grid density")
    half_width = (density - density.min()) / span * HALF_WIDTH
    adjacent = sample[(sample >= q1 - 1.5 * iqr) & (sample <= q3 + 1.5 * iqr)]
    return {"grid": grid.tolist(), "width": half_width.tolist(), "box": [q1, q3], "median": median,
            "whisker": [float(adjacent[0]), float(adjacent[-1])]}


@command("vioplot", 7)
def cmd_vioplot(it, rest):
    p = parse_standard(rest)
    if any(v is not None for v in (p.if_, p.in_, p.weight, p.using, p.exp)):
        raise Unsupported("vioplot qualifiers, weights, or expressions")
    opts = {name.lower(): value for name, value in p.options.items()}
    for name, value in opts.items():
        if name not in OPTIONS or not isinstance(value, str):
            raise Unsupported(f"vioplot option {name}")
    names, group = p.varlist.split(), opts.get("over", "").split()
    if len(names) != 1 or len(group) != 1:
        raise Unsupported("vioplot requires one variable and one over() variable")
    values, groups = it.ds.find(names[0]), it.ds.find(group[0])
    if values.isstr or groups.isstr:
        raise Unsupported("vioplot requires numeric variables")
    if "xscale" in opts and opts["xscale"].strip().lower() != "noline":
        raise Unsupported("vioplot xscale() other than noline")
    if "yscale" in opts and opts["yscale"].strip().lower() != "off":
        raise Unsupported("vioplot yscale() other than off")
    ok = (values.data < M.SYSMISS) & (groups.data < M.SYSMISS)
    data, category = values.data[ok], groups.data[ok]
    levels = np.unique(category)
    if not len(levels):
        raise StataError("no observations", 2000)
    labels = (_xlabel(opts["xlabel"], len(levels)) if "xlabel" in opts
              else [(i, gnum(level, 9)) for i, level in enumerate(levels, 1)])
    density_color, bar_color, line_color = (
        _color(opts[key]) if key in opts else default
        for key, default in (("density", figure.HIST_FILL), ("bar", figure.STROKE), ("line", figure.BLACK))
    )
    ytitle = _text(opts["ytitle"]) if "ytitle" in opts else (values.label or values.name)
    title = _text(opts.get("title", ""))
    if not all(graph._valid_xml_text(text) for text in [title, ytitle, *(label for _, label in labels)]):
        raise Unsupported("vioplot title or label contains invalid text")
    g = {"kind": "vioplot", "violins": [_violin(data[category == level]) for level in levels],
         "labels": labels, "yticks": _ylabel(opts["ylabel"]) if "ylabel" in opts else [],
         "xline": "xscale" not in opts, "yaxis": "yscale" not in opts,
         "title": title, "ytitle": ytitle,
         "colors": [density_color, bar_color, line_color]}
    ranges(g)
    graph._store(it)["Graph"] = it.graph = g


def read_state(g):
    """Validate the data-only metadata before accepting a saved violin."""
    def numbers(row, size):
        return (isinstance(row, list) and len(row) == size
                and all(type(v) in (int, float) and math.isfinite(v) for v in row))

    if not isinstance(g, dict) or g.get("kind") != "vioplot":
        raise ValueError("unexpected violin graph state")
    violins = g["violins"]
    if not isinstance(violins, list) or not violins:
        raise ValueError("empty saved violin graph")
    if len(violins) * 2 * GRID_SIZE > graph.GPH_DRAW_LIMIT:
        raise ValueError("saved violin drawing is too large")
    for violin in violins:
        if not isinstance(violin, dict):
            raise ValueError("invalid saved violin")
        grid, width, box, whisker, median = (violin[key] for key in ("grid", "width", "box", "whisker", "median"))
        if (not numbers(grid, GRID_SIZE) or grid != sorted(grid) or grid[0] >= grid[-1]
                or not numbers(width, GRID_SIZE) or min(width) < 0 or max(width) > HALF_WIDTH
                or not numbers(box, 2) or not numbers(whisker, 2) or not numbers([median], 1)
                or not grid[0] <= whisker[0] <= box[0] <= median <= box[1] <= whisker[1] <= grid[-1]):
            raise ValueError("invalid saved violin geometry")
    labels, yticks, colors = (g[key] for key in ("labels", "yticks", "colors"))
    if (not isinstance(labels, list) or len(labels) > len(violins) or any(
            not isinstance(row, list) or len(row) != 2 or type(row[0]) is not int
            or not 1 <= row[0] <= len(violins) or not graph._valid_xml_text(row[1]) for row in labels)
            or not isinstance(yticks, list) or len(yticks) > 200 or not numbers(yticks, len(yticks))
            or not isinstance(colors, list) or len(colors) != 3
            or any(not isinstance(c, str) or not re.fullmatch(r"#[0-9a-fA-F]{6}", c) for c in colors)
            or any(type(g[k]) is not bool for k in ("xline", "yaxis"))
            or any(not graph._valid_xml_text(g[k]) for k in ("title", "ytitle"))):
        raise ValueError("invalid saved violin axes or style")
    ranges(g)
    return g


def ranges(g):
    """Axis limits in data units, including the density tails and requested ticks."""
    y_ends = [y for violin in g["violins"] for y in (violin["grid"][0], violin["grid"][-1])]
    y_ends.extend(g["yticks"])
    lo, hi = min(y_ends), max(y_ends)
    pad = 0.05 * (hi - lo)
    lo, hi = lo - pad, hi + pad
    if not math.isfinite(hi - lo) or hi <= lo:
        raise Unsupported("vioplot y range outside the numeric range")
    return (0.5, len(g["violins"]) + 0.5), (lo, hi)


def layout(g, xlim=None, ylim=None):
    x_range, y_range = ranges(g)
    x0, x1 = x_range if xlim is None else xlim
    y0, y1 = y_range if ylim is None else ylim
    left = graph.L if g["yaxis"] else graph.R
    right, bottom, top = graph.W_PT - graph.R, graph.B, graph.H_PT - graph.T

    def sx(x):
        return left + (x - x0) / (x1 - x0) * (right - left)

    def sy(y):
        return bottom + (y - y0) / (y1 - y0) * (top - bottom)

    density, bar, line = g["colors"]
    shapes = []
    for center, violin in enumerate(g["violins"], 1):
        rows = list(zip(violin["grid"], violin["width"]))
        polygon = [(sx(center + w), sy(y)) for y, w in rows]
        polygon.extend((sx(center - w), sy(y)) for y, w in reversed(rows))
        shapes.append(("fill", polygon, density, None))
        lo, hi = violin["whisker"]
        shapes.append(("line", sx(center), sy(lo), sx(center), sy(hi), line, 0.6, None))
        q1, q3 = violin["box"]
        bar_width = min(7.0, sx(center + 0.12) - sx(center - 0.12))
        shapes.append(("rect", sx(center) - bar_width / 2, sy(q1), bar_width, sy(q3) - sy(q1), bar, None))
        shapes.append(("dot", sx(center), sy(violin["median"]), "#ffffff", None))
    if g["xline"]:
        shapes.append(("line", left, bottom, right, bottom, None, 0.5, None))
    for position, label in g["labels"]:
        shapes.append(("text", sx(position), bottom - 14, label, "c"))
    if g["yaxis"]:
        shapes.append(("line", left, bottom, left, top, None, 0.5, None))
        for tick in g["yticks"] or graph._ticks(y0, y1):
            shapes.append(("line", left, sy(tick), left - 4, sy(tick), None, 0.5, None))
            shapes.append(("text", left - 6, sy(tick) - 3, gnum(tick, 9), "r"))
        if g["ytitle"]:
            shapes.append(("vtext", 18, (bottom + top) / 2, g["ytitle"]))
    if g["title"]:
        shapes.append(("text", (left + right) / 2, graph.H_PT - 14, g["title"], "c"))
    return shapes
