"""Grouped means and other category statistics for graph bar, hbar and dot."""

import math
import re
from dataclasses import dataclass

import numpy as np

from .. import missing as M
from ..dataset import Variable
from ..errors import StataError, Unsupported
from ..fmt import gnum
from ..syntax import _match, parse_options, parse_standard, split_top, unquote
from . import graph
from .data import row_mask
from .twoway import PALETTE, XSCALE_LOOK, _classify, _text_arg

STATS = {"mean", "sum", "count", "min", "max", "asis"}
VAR = r"[A-Za-z_]\w*"
OVER_LABEL = re.compile(r"""\s*(\d+)\s+(`".*?"'|"[^"]*")(?=\s|$)""", re.S)


@dataclass(frozen=True)
class Over:
    var: Variable
    sort: int | str | None
    descending: bool
    relabel: dict[int, str]


def _options(text):
    """The standard parser checks syntax but collapses repeated options."""
    text = text.strip()
    while text:
        name = re.match(r"[A-Za-z_][A-Za-z0-9_.]*", text)[0]
        text = text[len(name):].lstrip()
        arg = True
        if text.startswith("("):
            end = _match(text, 0)
            arg, text = text[1:end], text[end + 1:].lstrip()
        yield name.lower(), arg


def _relabels(text):
    labels = {}
    while text.strip():
        match = OVER_LABEL.match(text)
        if not match:
            raise Unsupported('graph category relabel() requires pairs of an index and quoted text')
        index = int(match[1])
        if not index or index in labels:
            raise Unsupported(f"graph category relabel() invalid or repeated index {index}")
        labels[index] = unquote(match[2])
        text = text[match.end():]
    return labels


def _over(it, arg, nseries):
    group, options = split_top(arg)
    if not re.fullmatch(VAR, group.strip()):
        raise Unsupported("graph category over() requires one variable")
    o = {}
    for name, value in _options_checked(options):
        if (name not in {"sort", "descending", "label", "relabel"}
                or (value is True) != (name == "descending") or name in o):
            raise Unsupported(f"graph category over() option {name}")
        o[name] = value
    sort = o.get("sort")
    if sort is not None:
        sort = sort.strip()
        if re.fullmatch(r"\d+", sort):
            sort = int(sort) - 1
            if not 0 <= sort < nseries:
                raise Unsupported("graph category over() sort() series out of range")
        elif not re.fullmatch(VAR, sort):
            raise Unsupported(f"graph category over() sort({sort})")
    return Over(it.ds.find(group.strip()), sort, "descending" in o, _relabels(o.get("relabel", "")))


def _options_checked(text):
    parse_options(text or "")
    return _options(text or "")


def _graph_options(it, text, nseries):
    overs, headings = [], {}
    for name, value in _options(text):
        if name == "over" and isinstance(value, str):
            if len(overs) == 2:
                raise Unsupported("graph category more than two over() options")
            overs.append(_over(it, value, nseries))
            continue
        if name in {"marker", "bar"} and isinstance(value, str):
            index, _ = split_top(value)
            if not index.strip().isdecimal() or not 1 <= int(index) <= nseries:
                raise Unsupported(f"graph category {name}() series out of range")
            continue
        try:
            kind, canon = _classify(name, value, plot=True)
        except Unsupported:
            raise Unsupported(f"graph category option {name}") from None
        if canon in {"xscale", "yscale"} and isinstance(value, str):
            for sub in parse_options(value):
                if sub.lower() not in XSCALE_LOOK:
                    raise Unsupported(f"graph category {canon}() option {sub}")
        elif kind != "look":
            raise Unsupported(f"graph category option {name}")
        elif canon in {"title", "xtitle", "ytitle", "name"}:
            if not isinstance(value, str):
                raise Unsupported(f"graph category option {name} requires text")
            headings[canon] = _text_arg(value)
    if len(overs) == 2 and any(over.sort is not None for over in overs):
        # Outer statistic over all rows or per inner cell; inner order per outer group or
        # across them: the readings give different orders, so none is picked.
        raise Unsupported("graph category sort() with two over() options")
    return overs, headings


def _series(it, varlist):
    tokens = re.findall(r"\([^()]*\)|[^\s()]+|[()]", varlist)
    series = []
    stat = "mean"
    needs_variable = False
    for token in tokens:
        if token.startswith("(") and not needs_variable:
            stat = token[1:-1].strip().lower()
            if stat not in STATS:
                raise Unsupported(f"graph category statistic {stat or token}")
            needs_variable = True
        elif re.fullmatch(VAR, token):
            var = it.ds.find(token)
            if var.isstr:
                raise StataError("type mismatch", 109)
            series.append((stat, var))
            needs_variable = False
        else:
            raise Unsupported(f"graph category variable list item {token}")
    if not series or needs_variable:
        raise Unsupported("graph category requires an outcome after the statistic")
    return series


def _valid(var, data):
    return (data != "") if var.isstr else (data < M.SYSMISS)


def _levels(rows, var):
    groups = {}
    for row, level in zip(rows, var.data[rows].tolist()):
        groups.setdefault(level, []).append(row)
    return {level: np.asarray(groups[level], dtype=np.intp) for level in sorted(groups)}


def _summary(stat, values):
    if stat == "count":
        return float(len(values))
    if not len(values):
        return 0.0 if stat == "sum" else None
    if stat == "min":
        return float(values.min())
    if stat == "max":
        return float(values.max())
    if stat == "asis":
        return float(values[0])
    # Keep the result independent of the incoming row order.
    ordered = sorted(values)
    try:
        total = math.fsum(ordered)
    except OverflowError:
        divisor = len(ordered)
        average = math.fsum(value / divisor for value in ordered)
        total = average if stat == "mean" else average * divisor
        return total
    return total / len(ordered) if stat == "mean" else total


def _cell(rows, series, complete, key):
    results = []
    common = rows[complete[rows]]
    for stat, var in series:
        if stat == "asis" and len(rows) != 1:
            raise Unsupported(f"graph category asis requires one row in cell {key!r} ({var.name})")
        values = var.data[rows]
        value = _summary(stat, values[_valid(var, values)])
        if len(common) != len(rows) and value != _summary(stat, var.data[common]):
            raise Unsupported(f"graph category missing-value readings disagree in cell {key!r} ({var.name})")
        if value is not None and not math.isfinite(value):
            raise Unsupported(f"graph category {stat} outside the numeric range in cell {key!r} ({var.name})")
        results.append(value)
    return tuple(results)


def _ordered(over, groups, values, it):
    keys = list(groups)
    if isinstance(over.sort, int):
        order = values
        if any(value is None for value in order.values()):
            raise Unsupported(f"graph category over({over.var.name}) has a missing sort statistic")
    elif over.sort is not None:
        var = it.ds.find(over.sort)
        order = {}
        for key, rows in groups.items():
            data = var.data[rows]
            if not _valid(var, data[:1])[0] or not np.all(data == data[0]):
                raise Unsupported(f"graph category sort({var.name}) must be nonmissing and constant in cell {key!r}")
            order[key] = data[0]
    else:
        return keys[::-1] if over.descending else keys
    if len(set(order.values())) != len(keys):
        sort = over.sort + 1 if isinstance(over.sort, int) else over.sort
        raise Unsupported(f"graph category over({over.var.name}) sort({sort}) tie")
    return sorted(keys, key=order.__getitem__, reverse=over.descending)


def _labels(it, over, rows):
    var = over.var
    labels = it.ds.value_labels.get(var.vlabel, {})
    return {level: over.relabel.get(index, level if var.isstr else labels.get(level, gnum(level, 9)))
            for index, level in enumerate(_levels(rows, var), 1)}


def _cells(it, overs, rows, series, complete, prefix=()):
    if not overs:
        return [(prefix, _cell(rows, series, complete, prefix))]
    over, *inner = overs
    groups = _levels(rows, over.var)
    children = {key: _cells(it, inner, sample, series, complete, (*prefix, key))
                for key, sample in groups.items()}
    values = {}
    if isinstance(over.sort, int):
        # sort() is refused with two over(), so each child is one cell.
        values = {key: child[0][1][over.sort] for key, child in children.items()}
    return [cell for key in _ordered(over, groups, values, it) for cell in children[key]]


def draw(it, kind, rest):
    parsed = parse_standard(rest, using=False)
    if parsed.weight:
        raise Unsupported(f"graph category weights ({parsed.weight[0]})")
    if parsed.exp is not None:
        raise Unsupported("graph category outcome expression")
    series = _series(it, parsed.varlist)
    overs, headings = _graph_options(it, parsed.opt_text, len(series))
    keep = row_mask(it, parsed)
    for over in overs:
        keep &= _valid(over.var, over.var.data)
    rows = np.flatnonzero(keep)
    if not len(rows):
        raise StataError("no observations", 2000)
    complete = keep.copy()
    for _, var in series:
        complete &= _valid(var, var.data)
    cells = _cells(it, overs, rows, series, complete)
    labels = [_labels(it, over, rows) for over in overs]
    g = {"kind": "category", "style": kind, "series": tuple((stat, var.name) for stat, var in series),
         "cells": tuple(cells),
         "labels": tuple(tuple(table[key] for table, key in zip(labels, keys)) for keys, _ in cells),
         "title": headings.get("title", ""), "ylab": headings.get("ytitle", ""), "xlab": headings.get("xtitle", "")}
    layout(g)
    graphs = graph._store(it)
    graphs["Graph"] = g
    if headings.get("name"):
        graphs[headings["name"]] = g
    it.graph = g


def layout(g):
    horizontal = g["style"] != "bar"
    labels = [tuple(text for text in parts if text) for parts in g["labels"]]
    measured = (" / ".join(parts) for parts in labels) if horizontal else (p for parts in labels for p in parts)
    text_width = max(map(len, measured), default=0) * 4.4
    left = max(graph.L, text_width + 28) if horizontal else graph.L
    bottom = graph.B + (9 if not horizontal and len(g["labels"][0]) == 2 else 0)
    width, height = graph.W_PT, graph.H_PT
    if horizontal:
        width = max(width, left + graph.W_PT - graph.L)
    else:
        width = max(width, left + graph.R + len(labels) * (text_width + 4))
    g["width"] = width
    right, top = width - graph.R, height - graph.T

    values = [value for _, cell in g["cells"] for value in cell if value is not None]
    if not values:
        raise Unsupported("graph category has no plottable values")
    low, high = min(0, min(values)), max(0, max(values))
    if low == high:
        high = 1.0
    span = high - low
    ticks = graph._ticks(low, high)
    slot = ((top - bottom) if horizontal else (right - left)) / len(labels)
    nseries = len(g["series"])

    def xval(value):
        return left + (value - low) / span * (right - left)

    def yval(value):
        return bottom + (value - low) / span * (top - bottom)

    shapes = [("line", left, bottom, right, bottom, None, 0.5, None),
              ("line", left, bottom, left, top, None, 0.5, None)]
    for tick in ticks:
        text = gnum(tick, 9)
        if horizontal:
            x = xval(tick)
            shapes.extend([("line", x, bottom, x, bottom - 4, None, 0.5, None),
                           ("text", x, bottom - 14, text, "c")])
        else:
            y = yval(tick)
            shapes.extend([("line", left, y, left - 4, y, None, 0.5, None),
                           ("text", left - 6, y - 3, text, "r")])

    unit = 0.8 * slot / nseries
    for index, ((_, cell), parts) in enumerate(zip(g["cells"], labels)):
        if horizontal:
            center = top - (index + 0.5) * slot
            text = " / ".join(parts)
            shapes.append(("text", left - 6, center - 3, text, "r"))
        else:
            center = left + (index + 0.5) * slot
            for line, text in enumerate(reversed(parts)):
                shapes.append(("text", center, bottom - 14 - 9 * line, text, "c"))
        for series, value in enumerate(cell):
            if value is None:
                continue
            color = PALETTE[series % len(PALETTE)]
            offset = (series - (nseries - 1) / 2) * unit
            if g["style"] == "dot":
                shapes.append(("dot", xval(value), center, color, None))
            elif horizontal:
                start, end = sorted((xval(value), xval(0)))
                shapes.append(("rect", start, center - offset - unit / 2, end - start, unit, color, None))
            else:
                start, end = sorted((yval(value), yval(0)))
                shapes.append(("rect", center + offset - unit / 2, start, unit, end - start, color, None))

    middle = (left + right) / 2
    value_title, category_title = g["ylab"], g["xlab"]
    bottom_title, side_title = (value_title, category_title) if horizontal else (category_title, value_title)
    if bottom_title:
        shapes.append(("text", middle, 8, bottom_title, "c"))
    if side_title:
        shapes.append(("vtext", 12, (bottom + top) / 2, side_title))
    if g["title"]:
        shapes.append(("text", width / 2, height - 14, g["title"], "c"))
    return shapes
