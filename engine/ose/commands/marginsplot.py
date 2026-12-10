"""Plot supported margins results, including saved lag grids."""
import json
import ntpath
import os
import re

import numpy as np

from .. import missing as M
from ..dta import MARGINS_GRID_MAGIC
from ..errors import StataError, Unsupported
from ..fmt import gnum
from ..interp import command
from ..syntax import opt_lookup, parse_options, parse_standard, scan, split_top, unquote
from .core import path_of, write_output
from .graph import L, MAX_COMBINED_CANVAS_PT, R, _layout, _svg
from .listing import display_option_names
from .margins_predictions import NUMBER
from .twoway import _axis_scale, _numlist

QUOTED_TEXT = r"""(?:"[^"]*"|`"(?:(?!"').)*"')"""
LABELED_TICK = re.compile(rf"\s*({NUMBER})\s+({QUOTED_TEXT})(?=\s|$)")
TICK_LINES = re.compile(r'"([^"]*)"\s+"([^"]*)"')
PLOT_OPTIONS = ("title() xtitle() ytitle() xlabel() ylabel() plot1() graphregion() legend() "
                "plotopts() recast() recastci() ci1opt() xsize() scheme() xscale()")
ORDINARY_OPTIONS = {key.removesuffix("()") for key in PLOT_OPTIONS.split()}
OFFSET_GRID_OPTIONS = "YSCAle() YLINe() plot1opts() plot2opts() ci2opts()"
OFFSET_GRID_ONLY = {key.removesuffix("()").lower() for key in OFFSET_GRID_OPTIONS.split()}
OFFSET_GRID_STYLES = {"plot1opts", "plot2opts", "ci1opt", "ci2opts"}
COLORS = {"black": "#000000", "gray": "#808080"}
TEXT_SIZES = {"medsmall": 7, "medlarge": 10}


def _save(it, argument, extension, data, *, require_replace=False):
    if not isinstance(argument, str):
        raise Unsupported("saving() requires a filename")
    target, options = split_top(argument)
    replace = options is not None and options.strip().lower() == "replace"
    if not replace and (require_replace or options is not None):
        raise Unsupported("saving() accepts only the replace option")
    target = target.strip()
    if not target or any(char.isspace() and not quoted for _, char, _, quoted in scan(target)):
        raise Unsupported("saving() requires a single filename")
    filename = unquote(target)
    suffix = ntpath.splitext(filename)[1]
    if not filename or (suffix and suffix.lower() != extension):
        raise Unsupported(f"saving() requires a {extension} filename")
    filename = filename if suffix else filename + extension
    path = path_of(it, filename)
    existed = os.path.lexists(path)
    try:
        write_output(path, data, replace=replace)
    except FileExistsError:
        raise StataError(f"file {filename} already exists", 602) from None
    except OSError:
        raise StataError(f"file {filename} could not be opened", 603) from None
    return filename, replace and not existed


def save_grid(it, argument, name, at, stats):
    data = {"at_variable": name, "at": at.tolist(),
            "margin": stats[0].tolist(), "se": stats[1].tolist(),
            "lower": stats[4].tolist(), "upper": stats[5].tolist()}
    return _save(it, argument, ".dta", MARGINS_GRID_MAGIC + (json.dumps(data, allow_nan=False) + "\n").encode())


def _title(arg):
    arg = arg.strip()
    if re.fullmatch(QUOTED_TEXT, arg):
        return unquote(arg)
    if not arg or any(char in arg for char in '`"(),'):
        raise Unsupported("marginsplot titles require a single text argument")
    return arg


def _labeled_ticks(arg):
    ticks = {}
    rest = arg.strip()
    while rest:
        match = LABELED_TICK.match(rest)
        if match is None:
            raise Unsupported('marginsplot xlabel() requires numeric positions paired with quoted labels')
        value = float(match[1])
        if not abs(value) <= M.MAXDOUBLE or value in ticks:
            raise Unsupported("marginsplot xlabel() requires distinct finite positions")
        label = unquote(match[2])
        if match[2].startswith('`"'):
            rows = TICK_LINES.fullmatch(label)
            if rows:
                label = rows.groups()
        ticks[value] = label
        rest = rest[match.end():]
    if not ticks:
        raise Unsupported("marginsplot xlabel() requires at least one labeled tick")
    return sorted(ticks.items())


def _graph(name, x, y, lower, upper, title):
    yname = "Fitted margin"
    common = {"xname": name, "ynames": [yname]}
    return {"kind": "twoway", "title": title, "xlab": name, "ylab": yname,
            "xscale": _axis_scale("", "x"), "yscale": _axis_scale("", "y"),
            "plots": [common | {"type": "rcap", "x": x, "y1": lower, "y2": upper},
                      common | {"type": "connected", "series": [{"name": yname, "segs": [(x, y)]}]}]}


def _suboptions(option, text, spec):
    options = opt_lookup(parse_options(text or ""), spec)
    arguments = {key.removesuffix("()").lower(): key.endswith("()") for key in spec.split()}
    if (len(display_option_names(text or "")) != len(options)
            or any(arguments.get(key) != isinstance(value, str) for key, value in options.items())):
        raise Unsupported(f"marginsplot {option}() suboptions")
    return options


def _style_value(option, argument, choices):
    value = unquote(str(argument).strip()).lower()
    if value not in choices:
        raise Unsupported(f"marginsplot {option}({argument})")
    return choices[value]


def _text_style(options, size, color):
    return (_style_value(size, options[size], TEXT_SIZES) if size in options else 8,
            _style_value(color, options[color], COLORS) if color in options else "#000000")


def _axis_look(graph, options, x):
    for axis in ("x", "y"):
        option = f"{axis}label"
        if option not in options:
            continue
        labels, text = split_top(options[option])
        look = _suboptions(option, text, "nogrid labsize() labcolor()")
        if look:
            graph[f"{axis}tick_style"] = _text_style(look, "labsize", "labcolor")
        if axis == "x":
            if labels.strip():
                ticks = _labeled_ticks(labels)
                graph["xticks"] = ticks
                graph["xscale"]["range"] = (ticks[0][0], ticks[-1][0])
            elif text is not None and look:
                graph["xticks"] = [(value, gnum(value)) for value in x]
            else:
                raise Unsupported("marginsplot xlabel() requires tick labels or options")
        else:
            ticks = _numlist(labels, "marginsplot ylabel()", expand=True)
            if not ticks:
                raise Unsupported("marginsplot ylabel() requires numeric ticks")
            graph["numeric_yticks"] = sorted(set(ticks))
            if "nogrid" in look:
                graph["dotted_ygrid"] = False
    if "xscale" in options:
        scale = _suboptions("xscale", options["xscale"], "Range()")
        if not scale:
            raise Unsupported("marginsplot xscale() requires range()")
        graph["xscale"] = _axis_scale(options["xscale"], "x")
        if "xticks" in graph:
            lo, hi = graph["xscale"]["range"]
            graph["xscale"]["range"] = (min(lo, graph["xticks"][0][0]), max(hi, graph["xticks"][-1][0]))


def _plot_look(graph, options, x, y):
    interval, point = graph["plots"]
    point_type = options.get("recast", "connected").strip().lower()
    interval_type = options.get("recastci", "rcap").strip().lower()
    if point_type not in ("connected", "scatter") or interval_type not in ("rcap", "rspike"):
        raise Unsupported("marginsplot recast() or recastci()")
    point["type"] = point_type
    interval["type"] = interval_type
    series = point["series"][0]
    if point_type == "scatter":
        del series["segs"]
        series.update(x=x, y=y)
    if "plotopts" in options:
        if "plot1" in options:
            raise Unsupported("marginsplot plotopts() with plot1()")
        look = _suboptions("plotopts", options["plotopts"], "MSYMbol() msize() mlcolor() mfcolor()")
        if look.get("msymbol", "O").strip() != "O":
            raise Unsupported("marginsplot plotopts() requires a filled circle")
        if "msize" in look:
            series["radius"] = _style_value("msize", look["msize"], {"medlarge": 3.1})
        if "mlcolor" in look or "mfcolor" in look:
            if any(unquote(look.get(key, "").strip()).lower() != "black" for key in ("mlcolor", "mfcolor")):
                raise Unsupported("marginsplot plotopts() requires matching black fill and outline")
            series["color"] = COLORS["black"]
    if "ci1opt" in options:
        look = _suboptions("ci1opt", options["ci1opt"], "color() lwidth()")
        if "color" in look:
            interval["color"] = _style_value("color", look["color"], COLORS)
        if "lwidth" in look:
            interval["width"] = _style_value("lwidth", look["lwidth"], {"medthick": 1.25})


def _offset_positions(x, plot_index, plot_count, spacing):
    """Place zero-based plot ordinals symmetrically around the category ticks."""
    return x + spacing * (plot_index - (plot_count - 1) / 2)


def _graph_look(graph, options, x):
    if "xtitle" in options:
        graph["xlab"] = _title(options["xtitle"])
    if "ytitle" in options:
        title, text = split_top(options["ytitle"])
        graph["ylab"] = _title(title)
        if text is not None:
            look = _suboptions("ytitle", text, "size() color()")
            if not look:
                raise Unsupported("marginsplot ytitle() suboptions")
            graph["ytitle_style"] = _text_style(look, "size", "color")
    if "scheme" in options:
        if options["scheme"].strip().lower() != "plotplain":
            raise Unsupported("marginsplot scheme() supports only plotplain")
        graph.update(dotted_ygrid=True, canvas_fill="#ffffff")
    if "xsize" in options:
        raw = options["xsize"].strip()
        width = float(raw) * 72 if re.fullmatch(NUMBER, raw) else 0
        if not L + R + 72 <= width <= MAX_COMBINED_CANVAS_PT:
            raise Unsupported("marginsplot xsize() outside the drawing range")
        graph["width"] = width
    _axis_look(graph, options, x)


def _ordinary_graph(results, options, *, dimension="_margins_at", offset=None):
    name, at = results[dimension]
    order = np.argsort(at)
    x = at[order]
    if np.any(x[1:] == x[:-1]):
        raise Unsupported("marginsplot requires distinct at() positions")
    # The margins table already contains the confidence limits from the fitted model.
    lower, upper = results["table"][4:6, order]
    y = results["b"][0, order]
    mark_x = x if offset is None else _offset_positions(x, 0, 1, offset)
    graph = _graph(name, mark_x, y, lower, upper, _title(options.get("title", '""')))
    _graph_look(graph, options, x)
    _plot_look(graph, options, mark_x, y)
    for option, setting in (("plot1", "color(black)"), ("graphregion", "color(white)"), ("legend", "off")):
        if option in options and re.sub(r"\s+", "", options[option]).lower() != setting:
            raise Unsupported(f"marginsplot {option}() supports only {setting}")
    if "plot1" in options:
        graph["plots"][1]["series"][0]["color"] = "#000000"
    if "graphregion" in options:
        graph["canvas_fill"] = "#ffffff"
    # The single-series renderer has no legend.
    return name, graph


def _offset_legend(text, points):
    # The two intervals are layers 1–2, and the two scatter plots are 3–4.
    labels = {}
    settings = []
    start = 0
    for end, char, depth, quoted in scan(text):
        if char != ")" or depth or quoted:
            continue
        clause = text[start:end + 1].strip()
        start = end + 1
        match = re.fullmatch(rf"label\s*\(\s*([34])\s+({QUOTED_TEXT})\s*\)", clause, re.I)
        if match is None:
            settings.append(clause)
            continue
        layer, label = int(match[1]), unquote(match[2])
        if layer in labels or not label.strip() or not label.isascii() or not label.isprintable():
            raise Unsupported("mplotoffset legend requires one printable label per scatter layer")
        labels[layer] = label
    if text[start:].strip():
        raise Unsupported("mplotoffset legend options")
    look = _suboptions("legend", " ".join(settings), "POSition() COLs() title() order()")
    order = look.get("order", "").split()
    if (look.get("position", "").strip() != "6" or look.get("cols", "").strip() != "2"
            or look.get("title", "").strip() != '""' or sorted(order) != ["3", "4"]
            or labels.keys() != {3, 4}):
        raise Unsupported("mplotoffset requires a two-column bottom legend for scatter layers 3 and 4")
    return [(points[int(layer) - 3]["series"][0]["color"], labels[int(layer)]) for layer in order]


def _offset_grid_graph(results, options, spacing):
    if (not (OFFSET_GRID_STYLES | {"legend"}) <= options.keys()
            or options.keys() & {"plot1", "plotopts", "graphregion"}
            or options.get("recast", "").strip().lower() != "scatter"
            or options.get("recastci", "").strip().lower() != "rspike"):
        raise Unsupported("mplotoffset two-series scatter and spike options")
    (name, at), (series_name, at_series) = results["_margins_factor_grid"]
    x, levels = np.unique(at), np.unique(at_series)
    if len(x) < 2 or len(levels) != 2 or len(at) != 2 * len(x):
        raise Unsupported("mplotoffset requires a complete grid with two series")
    title = _title(options.get("title", '""'))
    intervals, points = [], []
    for index, level in enumerate(levels):
        rows = np.flatnonzero(at_series == level)
        rows = rows[np.argsort(at[rows])]
        if not np.array_equal(at[rows], x):
            raise Unsupported("mplotoffset requires distinct x positions in each series")
        mark_x = _offset_positions(x, index, len(levels), spacing)
        if not np.all(np.abs(mark_x) <= M.MAXDOUBLE):
            raise Unsupported("mplotoffset positions outside the drawing range")
        y = results["b"][0, rows]
        lower, upper = results["table"][4:6, rows]
        graph = _graph(name, mark_x, y, lower, upper, title)
        ci_option = ("ci1opt", "ci2opts")[index]
        _plot_look(graph, options | {"ci1opt": options[ci_option]}, mark_x, y)
        plot_option = f"plot{index + 1}opts"
        look = _suboptions(plot_option, options[plot_option], "MSYMbol() MCOLor()")
        if look.get("msymbol", "").strip() != "O" or "mcolor" not in look:
            raise Unsupported(f"mplotoffset {plot_option}() requires a filled circle and color")
        interval, point = graph["plots"]
        if "color" not in interval:
            raise Unsupported(f"mplotoffset {ci_option}() requires a color")
        point["series"][0]["color"] = _style_value("mcolor", look["mcolor"], COLORS)
        intervals.append(interval)
        points.append(point)

    graph["plots"] = intervals + points
    _graph_look(graph, options, x)
    graph.setdefault("xticks", [(value, gnum(value)) for value in x])
    if "yscale" in options:
        if _suboptions("yscale", options["yscale"], "Range()").keys() != {"range"}:
            raise Unsupported("mplotoffset yscale() requires range()")
        graph["yscale"] = _axis_scale(options["yscale"], "y")
    if "yline" in options:
        line = options["yline"].strip()
        if not re.fullmatch(NUMBER, line) or not abs(float(line)) <= M.MAXDOUBLE:
            raise Unsupported("mplotoffset yline() requires one finite value")
        graph["refs"] = [("y", float(line))]
    graph["point_legend"] = _offset_legend(options["legend"], points)
    return f"{name} {series_name}", graph


@command("mplotoffset")
def cmd_mplotoffset(it, rest):
    parsed = parse_standard(rest, using=False)
    # The witnessed call uses the plural ci1opts() and abbreviated ylab().
    options = opt_lookup(parsed.options, PLOT_OPTIONS.replace("ylabel()", "YLABel()") +
                         " OFFset() ci1opts() " + OFFSET_GRID_OPTIONS)
    if (parsed.varlist or any(v is not None for v in (parsed.if_, parsed.in_, parsed.weight, parsed.exp))
            or len(display_option_names(parsed.opt_text)) != len(options)
            or any(not isinstance(arg, str) for arg in options.values())
            or options.keys() - (ORDINARY_OPTIONS | OFFSET_GRID_ONLY | {"offset", "ci1opts"})
            or {"ci1opt", "ci1opts"} <= options.keys()):
        raise Unsupported("mplotoffset syntax")
    raw_offset = options.pop("offset", "0.05").strip()
    if not re.fullmatch(NUMBER, raw_offset) or not abs(float(raw_offset)) <= M.MAXDOUBLE:
        raise Unsupported("mplotoffset requires a finite offset()")
    if "_margins_factor_grid" in it.r:
        if "ci1opts" in options:
            options["ci1opt"] = options.pop("ci1opts")
        name, graph = _offset_grid_graph(it.r, options, float(raw_offset))
    elif "_margins_over" in it.r and options.keys() <= ORDINARY_OPTIONS:
        name, graph = _ordinary_graph(it.r, options, dimension="_margins_over", offset=float(raw_offset))
    else:
        raise Unsupported("mplotoffset requires supported margins results and options")
    _layout(graph)
    _display_graph(it, name, graph)


def _display_graph(it, name, graph):
    it.graph = graph
    it.__dict__.setdefault("graphs", {})["Graph"] = graph
    it.print("")
    it.print(f"  Variables that uniquely identify margins: {name}")


@command("marginsplot")
def cmd_marginsplot(it, rest):
    parsed = parse_standard(rest, using=False)
    options = opt_lookup(parsed.options, PLOT_OPTIONS + " saving()")
    if (parsed.varlist or any(v is not None for v in (parsed.if_, parsed.in_, parsed.weight, parsed.exp))
            or len(display_option_names(parsed.opt_text)) != len(options)
            or any(not isinstance(arg, str) for arg in options.values())
            or options.keys() - (ORDINARY_OPTIONS | {"saving"})):
        raise Unsupported("marginsplot syntax")
    filename = None
    if "_lag_grid" in it.r:
        if options.keys() != {"title", "saving"}:
            raise Unsupported("saved-grid marginsplot requires title() and saving(name, replace)")
        name, at, stats = it.r["_lag_grid"]
        graph = _graph(name, at, stats[0], stats[4], stats[5], unquote(options["title"]))
        data = b"<!-- Open Stats Engine graph document -->\n" + _svg(_layout(graph))
        filename, missing = _save(it, options["saving"], ".gph", data, require_replace=True)
    else:
        if "_margins_at" not in it.r:
            raise Unsupported("marginsplot requires preceding single-variable predictive margins")
        if "saving" in options:
            raise Unsupported("use graph save after ordinary marginsplot")
        name, graph = _ordinary_graph(it.r, options)
        _layout(graph)
    _display_graph(it, name, graph)
    if filename is not None:
        if missing:
            it.print(f"(note: file {filename} not found)")
        it.print(f"(file {filename} saved)")
