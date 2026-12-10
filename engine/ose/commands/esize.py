"""The witnessed two-sample effect-size table at 95% confidence."""

from math import exp, hypot, isfinite, lgamma, sqrt
import re
from statistics import mean, stdev

import numpy as np
from scipy.optimize import brentq
from scipy.stats import nct

from ..errors import Unsupported
from ..fmt import gnum, lead, strip0
from ..interp import command
from ..macro import NAME
from ..missing import is_missing
from ..syntax import parse_standard
from .data import row_mask

ROWS = ("Cohen's d", "Hedges's g", "Glass's Delta 1", "Glass's Delta 2", "Point-biserial r")
RULE = "-" * 57
ZERO_FILTER = re.compile(rf"({NAME.pattern})\s*==\s*0")
OPTIONS = re.compile(rf"by\s*\(\s*({NAME.pattern})\s*\)\s+all(?:\s+level\s*\(\s*95\s*\))?")


def _interval(estimate, scale, df):
    """Invert the noncentral t tails at a nonnegative pivot, then restore the sign."""
    pivot = abs(estimate) / scale
    try:
        lower, upper = (
            scale * brentq(lambda nc: nct.cdf(pivot, df, nc) - target,
                           pivot - 16, pivot + 16, xtol=1e-13)
            for target in (0.975, 0.025)
        )
    except (ValueError, RuntimeError) as error:
        raise Unsupported("esize noncentral t interval could not be bracketed and inverted") from error
    return (estimate, -upper, -lower) if estimate < 0 else (estimate, lower, upper)


def _seven_place_cell(value):
    token = strip0(f"{value:.7f}")
    return "0" if token == "-0" else lead(token)


def _hedges_rows(df, d_row):
    """Apply the two corrections to the estimate and both endpoints."""
    half_df = df / 2
    exact_j = exp(lgamma(half_df) - lgamma(half_df - 0.5)) / sqrt(half_df)
    approximate_j = 1 - 3 / (4 * df - 1)
    return (tuple(value * exact_j for value in d_row),
            tuple(value * approximate_j for value in d_row))


def _guarded_hedges(df, d_row):
    exact, approximate = _hedges_rows(df, d_row)
    if tuple(map(_seven_place_cell, exact)) != tuple(map(_seven_place_cell, approximate)):
        raise Unsupported("esize Hedges corrections disagree at display precision")
    if tuple(gnum(v, 9) for v in exact) != tuple(gnum(v, 9) for v in approximate):
        raise Unsupported("esize Hedges corrections disagree in the engine display")
    return exact


def _effect_rows(first, second):
    n0, n1 = len(first), len(second)
    df = n0 + n1 - 2
    scale = sqrt(1 / n0 + 1 / n1)
    sd0, sd1 = stdev(first), stdev(second)
    difference = mean(first) - mean(second)
    if not all(isfinite(v) for v in (sd0, sd1, difference)) or min(sd0, sd1) <= 0:
        raise Unsupported("esize requires finite moments and two nonconstant samples")
    pooled_sd = hypot(sd0 * sqrt((n0 - 1) / df), sd1 * sqrt((n1 - 1) / df))
    d, delta0, delta1 = (difference / sd for sd in (pooled_sd, sd0, sd1))
    if not all(isfinite(effect / scale) for effect in (d, delta0, delta1)):
        raise Unsupported("esize noncentral t pivot outside the finite numeric range")
    d_row = _interval(d, scale, df)
    g_row = _guarded_hedges(df, d_row)
    r_scale = sqrt(df) * scale
    return (d_row, g_row, _interval(delta0, scale, n0 - 1), _interval(delta1, scale, n1 - 1),
            tuple(v / hypot(v, r_scale) for v in d_row))


def _display_rows(rows):
    cells = []
    for row in rows:
        tokens = tuple(gnum(value, 9) for value in row)
        if tokens != tuple(map(_seven_place_cell, row)):
            raise Unsupported("esize cell outside the witnessed seven-place display")
        cells.append(tokens)
    return cells


@command("esize")
def cmd_esize(it, rest):
    parts = rest.split(maxsplit=1)
    if len(parts) != 2 or parts[0] != "twosample":
        raise Unsupported("esize requires the twosample form")
    p = parse_standard(parts[1], using=False)
    options = OPTIONS.fullmatch(p.opt_text.strip())
    condition = ZERO_FILTER.fullmatch(p.if_ or "")
    if (not NAME.fullmatch(p.varlist) or options is None or condition is None
            or p.exp is not None or p.in_ is not None or p.weight
            or it.by is not None or it.by_rows is not None):
        raise Unsupported("esize requires twosample var if var == 0, by(group) all at 95%")
    outcome = it.ds.find(p.varlist)
    group = it.ds.find(options[1])
    if outcome.isstr or group.isstr or group.vlabel or it.ds.find(condition[1]).isstr:
        raise Unsupported("esize requires numeric variables and an unlabeled group")
    included = row_mask(it, p)
    x, g = outcome.data[included], group.data[included]
    if np.any(is_missing(x) | is_missing(g) | ~np.isfinite(x) | ~np.isfinite(g)):
        raise Unsupported("esize missing outcome or group inside the selected sample")
    if set(np.unique(g)) != {0, 1}:
        raise Unsupported("esize requires exactly two groups coded 0 and 1")
    first, second = (x[g == code].tolist() for code in (0, 1))
    n0, n1 = len(first), len(second)
    if min(n0, n1) < 2 or not 924 <= n0 + n1 - 2 <= 945:
        raise Unsupported("esize requires at least two observations per group and residual df 924–945")
    if it.linesize() < len(RULE):
        raise Unsupported("esize table width at this linesize")
    rows = _display_rows(_effect_rows(first, second))

    it.r = {"_unavailable": "esize stored results"}
    it.print("")
    it.print("Effect size based on mean comparison")
    it.print("")
    it.print(f"{'Obs per group:':>45}")
    for code, count in enumerate((n0, n1)):
        label = f"{group.name}=={code}"
        it.print(f"{label:>44} ={count:>11}")
    it.print(RULE)
    it.print("        Effect size |   Estimate     [95% conf. interval]")
    it.print("-" * 20 + "+" + "-" * 36)
    for label, (estimate, lower, upper) in zip(ROWS, rows, strict=True):
        it.print(f"{label:>19} |{estimate:>11}{lower:>13}{upper:>12}")
    it.print(RULE)
