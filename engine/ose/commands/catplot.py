"""Grouped percentages: each arm's complete response counts sum to 100%."""
import re

import numpy as np

from .. import missing as M
from ..errors import StataError, Unsupported
from ..fmt import gnum
from ..interp import command
from ..syntax import _match, parse_standard, split_top, unquote
from . import figure, graph
from .data import row_mask
from .twoway import PALETTE, _NUM, _numlist


SCHEMES = ("plotplain", "plotplainblind")
COLORS = {"black": figure.BLACK, "gray": "#808080"}
OPTION_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\s*")
OPTION_INDEX = re.compile(r"[1-9][0-9]*")
RELABEL = re.compile(r'\s*([1-9][0-9]*)\s+"([^"]+)"(?=\s|$)')
ARGUMENTS = ("recast", "percent", "bar", "title", "ytitle", "ylabel", "yscale",
             "var1opts", "var2opts", "legend", "graphregion", "plotregion", "scheme")
DEFAULT_TICKS = (0, 25, 50, 75, 100)
TEXT_SIZE = {None: 8, "small": 7}
VSMALL_SIZE = 6
AXIS_TEXT_SIZE = 14
CATEGORY_TEXT_SIZE = {None: 16, "small": 15}
TITLE_SIZE = 18
TITLE_BASELINE_INSET = TITLE_SIZE + 6
TITLE_CLEARANCE = 8


def _options(text, arguments, *, flags=(), repeated=None):
    """Read full option names and retain repeated bar() arguments."""
    options = {repeated: []} if repeated is not None else {}
    i = 0
    while i < len(text):
        if text[i].isspace():
            i += 1
            continue
        match = OPTION_NAME.match(text, i)
        if not match:
            raise Unsupported("catplot option syntax")
        name, i = match[0].strip().lower(), match.end()
        value = True
        if i < len(text) and text[i] == "(":
            end = _match(text, i)
            if text[end] != ")":
                raise Unsupported(f"catplot option {name}")
            value = text[i + 1:end].strip()
            i = end + 1
        if name == repeated and isinstance(value, str):
            options[name].append(value)
        elif name not in options and (name in arguments if isinstance(value, str) else name in flags):
            options[name] = value
        else:
            raise Unsupported(f"catplot option {name}")
    return options


def _positive_int(text, limit, option):
    if (not OPTION_INDEX.fullmatch(text) or len(text) > len(str(limit))
            or not 1 <= int(text) <= limit):
        raise Unsupported(f"catplot {option} requires a positive integer up to {limit}")
    return int(text)


def _color(text):
    if text.lower() not in COLORS:
        raise Unsupported("catplot color other than black or gray")
    return COLORS[text.lower()]


def _title(text):
    if not re.fullmatch(r'(?:"[^"]*"|[^,"\s()]+)', text):
        raise Unsupported("catplot title requires a single label")
    return unquote(text)


def _label_options(text, labels):
    options = _options(text, ("label", "relabel"))
    look = _options(options.get("label", ""), ("labsize", "labcolor"))
    size = look.get("labsize", "").lower() if "labsize" in look else None
    if size not in (None, "small"):
        raise Unsupported("catplot labsize other than small")
    color = _color(look.get("labcolor", "black"))
    relabel = options.get("relabel", "")
    if "relabel" in options and not relabel:
        raise Unsupported("catplot relabel requires positions and quoted labels")
    seen = set()
    while relabel:
        match = RELABEL.match(relabel)
        if not match:
            raise Unsupported("catplot relabel requires positions and quoted labels")
        position = _positive_int(match[1], len(labels), "relabel position")
        if position in seen:
            raise Unsupported("catplot relabel positions must be distinct")
        seen.add(position)
        labels[position - 1] = match[2]
        relabel = relabel[match.end():].lstrip()
    return {"size": size, "color": color}


def _bar_colors(styles, n):
    fills = [PALETTE[i % len(PALETTE)] for i in range(n)]
    seen = set()
    for style in styles:
        position, options = split_top(style)
        index = _positive_int(position.strip(), n, "bar position") - 1
        if index in seen:
            raise Unsupported("catplot bar positions must be distinct")
        seen.add(index)
        look = _options(options or "", ("color", "fintensity"))
        if not look:
            raise Unsupported("catplot bar requires style options")
        fill = _color(look["color"]) if "color" in look else fills[index]
        if "fintensity" in look:
            if look["fintensity"].lower() != "inten80":
                raise Unsupported("catplot fintensity other than inten80")
            fill = "#" + "".join(f"{round((4 * c + 255) / 5):02x}" for c in figure.rgb(fill, None))
        fills[index] = fill
    return fills


def _numbers(text, length, option):
    fields = text.split()
    if len(fields) != length or any(not re.fullmatch(_NUM, field) for field in fields):
        raise Unsupported(f"catplot {option} requires {length} numbers")
    return list(map(float, fields))


def _axis(options):
    ticks = list(DEFAULT_TICKS)
    label_color = line_color = figure.BLACK
    lower, upper = 0, 100
    if "ylabel" in options:
        sequence, look = split_top(options["ylabel"])
        match = re.fullmatch(rf"\s*({_NUM})\s*\(\s*({_NUM})\s*\)\s*({_NUM})\s*", sequence)
        if not match:
            raise Unsupported("catplot ylabel requires start(step)end")
        start, step, end = map(float, match.groups())
        if not -1e9 <= start <= end <= 1e9 or not 0 < step <= 2e9:
            raise Unsupported("catplot ylabel requires a rising numeric sequence within the drawing range")
        ticks = _numlist(sequence, "catplot ylabel", expand=True)
        if any(a >= b for a, b in zip(ticks, ticks[1:])):
            raise Unsupported("catplot ylabel ticks must increase")
        style = _options(look or "", ("labcolor",))
        label_color = _color(style.get("labcolor", "black"))
    if "yscale" in options:
        scale = _options(options["yscale"], ("range", "lc"))
        if not scale:
            raise Unsupported("catplot yscale requires range or line color")
        if "range" in scale:
            lower, upper = _numbers(scale["range"], 2, "yscale range")
            if not -1e9 <= lower < upper <= 1e9:
                raise Unsupported("catplot yscale range must increase within the drawing range")
        line_color = _color(scale.get("lc", "black"))
    return {"range": [min(lower, 0, ticks[0]), max(upper, 100, ticks[-1])],
            "ticks": ticks, "line_color": line_color, "label_color": label_color}


def _margins(options):
    margins = [0.0] * 4
    for name in ("graphregion", "plotregion"):
        if name in options:
            region = _options(options[name], ("margin",))
            if "margin" not in region:
                raise Unsupported(f"catplot {name} requires margin")
            offsets = _numbers(region["margin"], 4, f"{name} margin")
            if any(not 0 <= offset <= graph.W_PT for offset in offsets):
                raise Unsupported(f"catplot {name} margin outside the drawing range")
            margins = [a + b for a, b in zip(margins, offsets)]
    return margins


def _levels(it, arm, category, rows):
    a, b = arm.data, category.data
    rows &= np.isfinite(a) & np.isfinite(b) & (a < M.SYSMISS) & (b < M.SYSMISS)
    if not rows.any():
        raise StataError("no observations", 2000)
    arms, arm_index = np.unique(a[rows], return_inverse=True)
    categories, category_index = np.unique(b[rows], return_inverse=True)
    if len(arms) * len(categories) > graph.GPH_DRAW_LIMIT:
        raise Unsupported("catplot has too many bar slots")
    cells = np.bincount(category_index * len(arms) + arm_index, minlength=len(arms) * len(categories))
    cells = cells.reshape(len(categories), len(arms))
    heights = (cells / cells.sum(axis=0) * 100).tolist()

    def labels(variable, values):
        table = it.ds.value_labels.get(variable.vlabel, {})
        return [table.get(value, gnum(value, 9)) for value in values]

    return heights, labels(arm, arms), labels(category, categories)


@command("catplot", 7)
def cmd_catplot(it, rest):
    main, arguments = split_top(rest)
    p = parse_standard(main)
    if any(v is not None for v in (p.in_, p.weight, p.using, p.exp)) or p.if_ == "":
        raise Unsupported("catplot qualifiers other than if, weights, or expressions")
    names = p.varlist.split()
    if len(names) != 2 or any(not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name) for name in names):
        raise Unsupported("catplot requires two numeric variables")
    arm, category = (it.ds.find(name) for name in names)
    if arm.isstr or category.isstr:
        raise Unsupported("catplot requires numeric variables")
    options = _options(arguments or "", ARGUMENTS, flags=("asyvar",), repeated="bar")
    if (options.get("recast", "").lower() != "bar" or "asyvar" not in options
            or options.get("percent") not in (names[0], arm.name)):
        raise Unsupported("catplot requires recast(bar), percent(first variable), and asyvar")
    if "ytitle" in options and _title(options["ytitle"]):
        raise Unsupported('catplot ytitle other than ""')
    scheme = options.get("scheme", "plotplain").lower()
    if scheme not in SCHEMES:
        raise Unsupported("catplot scheme other than plotplain or plotplainblind")
    axis, margins = _axis(options), _margins(options)
    bars, arm_labels, labels = _levels(it, arm, category, row_mask(it, p))
    arm_look = _label_options(options.get("var1opts", ""), arm_labels)
    label_look = _label_options(options.get("var2opts", ""), labels)
    fills = _bar_colors(options["bar"], len(arm_labels))
    cols = min(2, len(arm_labels))
    if "legend" in options:
        legend_options = _options(options["legend"], ("cols",))
        if "cols" not in legend_options:
            raise Unsupported("catplot legend requires cols")
        cols = _positive_int(legend_options["cols"], graph.GPH_DRAW_LIMIT, "legend cols")
    legend = {"keys": [{"fill": fill, "label": label} for fill, label in zip(fills, arm_labels)],
              "cols": cols, "labsize": arm_look["size"], "labcolor": arm_look["color"]}
    g = {"kind": "catplot", "bars": bars, "labels": labels, "label_style": label_look,
         "axis": axis, "title": _title(options["title"]) if "title" in options else "",
         "scheme": scheme, "legend": legend, "margins": margins}
    try:
        read_state(g)
    except ValueError as exc:
        raise Unsupported(str(exc)) from None
    graph._store(it)["Graph"] = it.graph = g


def _fields(obj, fields, optional=()):
    return isinstance(obj, dict) and fields <= obj.keys() <= fields.union(optional)


def _color_value(text):
    return isinstance(text, str) and re.fullmatch(r"#[0-9a-fA-F]{6}", text) is not None


def _number(value, lower, upper):
    # The bounds reject infinities and NaN without coercing untrusted JSON integers.
    return type(value) in (int, float) and lower <= value <= upper


def _valid_label(text):
    return isinstance(text, str) and len(text) <= graph.GPH_DRAW_LIMIT and graph._valid_xml_text(text)


def _validate_legend(legend):
    if not _fields(legend, {"keys", "cols"}, ("labsize", "labcolor")):
        raise ValueError("invalid catplot legend")
    keys, cols = legend["keys"], legend["cols"]
    if (not isinstance(keys, list) or not 1 <= len(keys) <= graph.GPH_DRAW_LIMIT
            or type(cols) is not int or not 1 <= cols <= graph.GPH_DRAW_LIMIT
            or legend.get("labsize") not in (None, "small")
            or not _color_value(legend.get("labcolor", figure.BLACK))):
        raise ValueError("invalid catplot legend")
    work = 0
    for key in keys:
        if (not _fields(key, {"fill", "label"}) or not _color_value(key["fill"])
                or not _valid_label(key["label"]) or not key["label"].strip()):
            raise ValueError("invalid catplot legend key")
        work += 2 + len(key["label"])
        if work > graph.GPH_DRAW_LIMIT:
            raise ValueError("catplot legend exceeds the drawing limit")
    return work


def read_state(g):
    """Validate data-only ose-catplot-1 metadata and bound its drawing work."""
    if (not _fields(g, {"kind", "bars", "labels", "label_style", "axis",
                        "title", "scheme", "legend", "margins"})
            or g["kind"] != "catplot" or g["scheme"] not in SCHEMES or not _valid_label(g["title"])):
        raise ValueError("invalid saved catplot state")
    legend_work = _validate_legend(g["legend"])
    n_arms = len(g["legend"]["keys"])
    bars, labels, look = g["bars"], g["labels"], g["label_style"]
    if (not isinstance(bars, list) or not bars or not isinstance(labels, list) or len(labels) != len(bars)
            or not _fields(look, {"size", "color"}) or look["size"] not in (None, "small")
            or not _color_value(look["color"])):
        raise ValueError("invalid saved catplot bars or labels")
    # Charge all slots, including zero heights, before walking the matrix.
    work = legend_work + len(bars) * (n_arms + 1) + len(g["title"]) + 3
    if work > graph.GPH_DRAW_LIMIT:
        raise ValueError("saved catplot exceeds the drawing limit")
    for row, label in zip(bars, labels):
        if (not isinstance(row, list) or len(row) != n_arms or not _valid_label(label)
                or any(not _number(height, 0, 100) for height in row)):
            raise ValueError("invalid saved catplot bar or category label")
        work += len(label)
        if work > graph.GPH_DRAW_LIMIT:
            raise ValueError("saved catplot exceeds the drawing limit")
    axis, margins = g["axis"], g["margins"]
    if (not _fields(axis, {"range", "ticks", "line_color", "label_color"})
            or not _color_value(axis["line_color"]) or not _color_value(axis["label_color"])):
        raise ValueError("invalid saved catplot axis")
    limits, ticks = axis["range"], axis["ticks"]
    if (not isinstance(limits, list) or len(limits) != 2
            or not _number(limits[0], -1e9, 0) or not _number(limits[1], 100, 1e9)
            or not isinstance(ticks, list) or not 1 <= len(ticks) <= graph.GPH_DRAW_LIMIT):
        raise ValueError("invalid saved catplot range or ticks")
    previous = None
    for tick in ticks:
        if not _number(tick, *limits) or (previous is not None and tick <= previous):
            raise ValueError("invalid saved catplot tick")
        previous = tick
        work += 3 + len(gnum(tick, 9))
        if work > graph.GPH_DRAW_LIMIT:
            raise ValueError("saved catplot exceeds the drawing limit")
    if (not isinstance(margins, list) or len(margins) != 4
            or any(not _number(margin, 0, graph.W_PT) for margin in margins)
            or margins[0] + margins[1] >= graph.W_PT - graph.L - graph.R):
        raise ValueError("invalid saved catplot margins")
    _, band = _layout_legend(g["legend"], graph.W_PT, None)
    top_inset = TITLE_BASELINE_INSET + TITLE_CLEARANCE if g["title"] else graph.T
    if margins[2] + margins[3] + band >= graph.H_PT - graph.B - top_inset:
        raise ValueError("saved catplot margins or legend leave no plot area")
    return g


def _layout_legend(legend, canvas_width, labsize):
    default_size = TEXT_SIZE[legend.get("labsize")]
    size = VSMALL_SIZE if labsize == "vsmall" else default_size
    # The contract's ratios use a common scale for swatches and gaps. The label
    # override changes the label font independently of those style dimensions.
    unit = TEXT_SIZE[None]
    swatch_width, swatch_height = 1.5 * unit, 0.625 * unit
    label_gap, key_gap = 1.125 * unit, 2.75 * unit
    cols, keys = legend["cols"], legend["keys"]
    rows = []
    widest_default = 0
    for index in range(0, len(keys), cols):
        row = keys[index:index + cols]
        widths = [swatch_width + label_gap + len(key["label"]) * size / 2 for key in row]
        width = sum(widths) + (len(row) - 1) * key_gap
        default_extra = sum(len(key["label"]) for key in row) * (default_size - size) / 2
        widest_default = max(widest_default, width + default_extra)
        rows.append((row, widths, width))
    scale = min(1.0, canvas_width / (widest_default + unit))
    size, swatch_width, swatch_height, label_gap, key_gap = [
        value * scale for value in (size, swatch_width, swatch_height, label_gap, key_gap)]
    # The upper and lower allowances include the text above and below its baseline.
    row_height = max(1.5 * default_size * scale, 2 * swatch_height)
    band = (len(rows) + 1) * row_height
    shapes = []
    for i, (row, widths, width) in enumerate(rows):
        x = (canvas_width - width * scale) / 2
        y = band - (i + 1) * row_height
        for key, key_width in zip(row, widths):
            swatch_bottom = y + default_size * scale / 4 - swatch_height / 2
            shapes.append(("rect", x, swatch_bottom, swatch_width, swatch_height, key["fill"], None))
            shapes.append(("text", x + swatch_width + label_gap, y, key["label"], "l", size))
            x += key_width * scale + key_gap
    return shapes, band


def legend_layout(legend, canvas_width, *, labsize=None):
    """Return a centered legend in a bottom-origin band and its occupied height."""
    _validate_legend(legend)
    if not _number(canvas_width, 1, 1e9) or labsize not in (None, "vsmall"):
        raise ValueError("invalid catplot legend canvas or labsize")
    return _layout_legend(legend, canvas_width, labsize)


def layout(g, *, show_legend=True):
    """Draw a panel using only its data-unit state."""
    legend, band = legend_layout(g["legend"], graph.W_PT) if show_legend else ([], 0.0)
    ml, mr, mb, mt = g["margins"]
    left, right = graph.L + ml, graph.W_PT - graph.R - mr
    top_inset = TITLE_BASELINE_INSET + TITLE_CLEARANCE if g["title"] else graph.T
    bottom, top = graph.B + mb + band, graph.H_PT - top_inset - mt
    axis = g["axis"]
    ymin, ymax = axis["range"]

    def sy(value):
        return bottom + (value - ymin) / (ymax - ymin) * (top - bottom)

    shapes = []
    for tick in axis["ticks"]:
        y = sy(tick)
        shapes.append(("line", left, y, right, y, "#dddddd", 0.5, None))
        shapes.append(("line", left - 4, y, left, y, axis["line_color"], 0.5, None))
        shapes.append(("text", left - 6, y - AXIS_TEXT_SIZE / 3, gnum(tick, 9), "r", AXIS_TEXT_SIZE,
                       axis["label_color"]))
    shapes.append(("line", left, bottom, left, top, axis["line_color"], 0.5, None))
    zero = sy(0)
    keys = g["legend"]["keys"]
    label_style = g["label_style"]
    group_width = (right - left) / len(g["bars"])
    bar_width = 0.72 * group_width / len(keys)
    for group, (bars, label) in enumerate(zip(g["bars"], g["labels"])):
        center = left + group_width * (group + 0.5)
        start = center - len(keys) * bar_width / 2
        for arm, (height, key) in enumerate(zip(bars, keys)):
            if height > 0:
                x = start + arm * bar_width
                shapes.append(("rect", x, zero, bar_width, height / (ymax - ymin) * (top - bottom),
                               key["fill"], None))
        shapes.append(("text", center, bottom - 19, label, "c", CATEGORY_TEXT_SIZE[label_style["size"]],
                       label_style["color"]))
    shapes.append(("line", left, zero, right, zero, axis["line_color"], 0.5, None))
    if g["title"]:
        shapes.append(("text", (left + right) / 2, graph.H_PT - TITLE_BASELINE_INSET, g["title"], "c", TITLE_SIZE))
    return shapes + legend
