"""Grouped box plots with a conservative quartile agreement check."""

import math
import re

import numpy as np

from .. import missing as M
from ..errors import StataError, Unsupported
from ..fmt import gnum
from ..syntax import parse_standard, scan, split_top, unquote
from .data import row_mask
from .egen import _percentile
from .graph import B, H_PT, L, R, T, W_PT, _ticks
from .twoway import PALETTE


# The engine's default graph look, shared with twoway and catplot: the first
# series colour, writer-default black for axes and outlines, light gridlines.
SERIES = PALETTE[0]
INK = None
GRID = "#dddddd"
MEDIAN = "#ffffff"


def _options(p):
    # The common options parser returns a dictionary. Look at the top-level
    # names in the original option text to catch duplicates it has collapsed.
    top = "".join(c if depth == 0 and not quoted and c != ")" else " "
                  for _, c, depth, quoted in scan(p.opt_text))
    seen = set()
    for name in re.findall(r"[A-Za-z_][A-Za-z0-9_.]*", top):
        if name not in ("over", "ytitle"):
            raise Unsupported(f"graph box option {name}")
        if name in seen:
            raise Unsupported(f"graph box repeated option {name}()")
        seen.add(name)

    over = p.options.get("over")
    if not isinstance(over, str) or not over.strip():
        raise Unsupported("graph box requires over(varname)")
    group, suboptions = split_top(over)
    if suboptions is not None:
        raise Unsupported(f"graph box over() suboptions: {suboptions.strip()}")
    if len(group.split()) != 1:
        raise Unsupported(f"graph box over() requires one variable: {group.strip()}")

    ytitle = p.options.get("ytitle")
    if ytitle is not None:
        title = ytitle.strip() if isinstance(ytitle, str) else ""
        if not re.fullmatch(r'"[^"]*"|`".*"\'', title, re.S):
            raise Unsupported("graph box ytitle() requires one quoted text argument")
        ytitle = unquote(title)
    return group.strip(), ytitle


def _summary(values, code, label):
    values = np.sort(values)
    quartiles = tuple(float(_percentile(values, p)) for p in (25, 50, 75))
    # Five common quartile rules: the default above, Tukey hinges and three
    # numpy methods. The marks are drawn only where all five agree.
    half = (len(values) + 1) // 2
    hinges = tuple(float(np.median(part)) for part in (values[:half], values, values[-half:]))
    estimates = [hinges] + [tuple(np.quantile(values, (0.25, 0.5, 0.75), method=method))
                            for method in ("linear", "inverted_cdf", "weibull")]
    if any(estimate != quartiles for estimate in estimates):
        raise Unsupported(f"graph box quartile rules disagree for group {code:g} ({label})")

    q1, median, q3 = quartiles
    padding = 1.5 * (q3 - q1)
    lower = values.searchsorted(q1 - padding, side="left")
    upper = values.searchsorted(q3 + padding, side="right")
    return {"code": code, "label": label, "q1": q1, "median": median, "q3": q3,
            "lower_whisker": float(values[lower]), "upper_whisker": float(values[upper - 1]),
            "outliers": values[:lower].tolist() + values[upper:].tolist()}


def build(it, rest):
    p = parse_standard(rest, using=False)
    if p.weight:
        raise Unsupported(f"graph box weights ({p.weight[0]})")
    names = p.varlist.split()
    if p.exp is not None:
        raise Unsupported("graph box outcome expression")
    if len(names) != 1:
        raise Unsupported(f"graph box requires one outcome variable: {p.varlist}")
    group_name, ytitle = _options(p)
    y, g = it.ds.find(names[0]), it.ds.find(group_name)
    if y.isstr or g.isstr:
        raise StataError("type mismatch", 109)
    keep = row_mask(it, p) & (y.data < M.SYSMISS) & (g.data < M.SYSMISS)
    if not keep.any():
        raise StataError("no observations", 2000)

    # As with twoway bar, np.unique orders positions by numeric level.
    values, codes = y.data[keep], g.data[keep]
    levels, positions = np.unique(codes, return_inverse=True)
    order = np.argsort(positions, kind="stable")
    rows = np.split(values[order], np.flatnonzero(np.diff(positions[order])) + 1)
    labels = it.ds.value_labels.get(g.vlabel, {})
    groups = [_summary(sample, float(level), labels.get(level, gnum(float(level), 9)))
              for level, sample in zip(levels, rows)]
    return {"kind": "box", "groups": groups, "ylab": (y.label or y.name) if ytitle is None else ytitle,
            "range": (float(values.min()), float(values.max()))}


def _group_shapes(group, x, slot, sy):
    low, bottom, middle, top, high = (sy(group[key]) for key in
                                     ("lower_whisker", "q1", "median", "q3", "upper_whisker"))
    half_box = min(22, 0.28 * slot)
    half_cap = half_box * 15 / 22
    radius = min(1.75, 0.18 * slot)
    left, right = x - half_box, x + half_box
    box = [(left, bottom), (right, bottom), (right, top), (left, top)]
    shapes = []
    for cap, edge in ((low, bottom), (high, top)):
        if cap != edge:
            shapes.extend([("line", x, edge, x, cap, SERIES, 0.85),
                           ("line", x - half_cap, cap, x + half_cap, cap, SERIES, 0.85)])
    shapes.extend([("fill", box, SERIES), ("poly", box + box[:1], INK, 0.55)])
    if round(bottom, 2) < round(middle, 2) < round(top, 2):
        inset = min(0.4, half_box / 2)
        shapes.append(("line", left + inset, middle, right - inset, middle, MEDIAN, 0.95))
    # The writers emit the same visible outline for rings at the same center.
    for center in sorted({round(sy(value), 2) for value in group["outliers"]}):
        ring = [(x + radius * math.cos(i * math.tau / 32),
                 center + radius * math.sin(i * math.tau / 32)) for i in range(32)]
        shapes.append(("poly", ring + ring[:1], SERIES, 0.8))
    return shapes


def layout(g):
    lo, hi = g["range"]
    span = hi - lo
    pad = 0.05 * span if span else max(0.05 * abs(lo), 1)
    lower, upper = lo - pad, hi + pad
    origin, unit = 0.0, 1.0
    # _ticks rounds to 12 decimal places and advances by addition. Use
    # relative coordinates if that rounding would collapse small steps or
    # if a step would be lost next to a large offset.
    if span and (span < 1e-10 or span <= 32 * math.ulp(max(abs(lo), abs(hi)))
                 or not math.isfinite(upper - lower)):
        origin, unit = lo, span
        lower, upper = -0.05, 1.05
    groups = g["groups"]
    right, top = W_PT - R, H_PT - T
    slot = (right - L) / len(groups)
    pos = lambda value: B + (value - lower) / (upper - lower) * (top - B)
    sy = lambda value: pos((value - origin) / unit)

    shapes = []
    for tick in _ticks(lower, upper):
        y = pos(tick)
        label = origin + tick * unit
        shapes.extend([("line", L, y, right, y, GRID, 0.5),
                       ("line", L - 4, y, L, y, INK, 0.65),
                       ("text", L - 6, y - 3, gnum(label, 9), "r")])
    shapes.extend([("line", L, B, L, top, INK, 0.65),
                   ("line", L, B, right, B, INK, 0.65)])
    if g["ylab"]:
        shapes.append(("vtext", 13, (B + top) / 2, g["ylab"]))
    for index, group in enumerate(groups):
        x = L + (index + 0.5) * slot
        shapes.extend(_group_shapes(group, x, slot, sy))
        shapes.append(("text", x, B - 15, group["label"], "c"))
    return shapes
