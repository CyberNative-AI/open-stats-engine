"""summarize."""
import math
import re
from unicodedata import east_asian_width

import numpy as np

from .. import missing as M
from ..errors import StataError, Unsupported
from ..fmt import gnum
from .fmtconfirm import require_integer_format
from ..interp import command
from ..syntax import opt_lookup, parse_standard
from .data import eval_expr, row_mask


TITLE_WRAP = 49
NAME_WIDTH = 12
# `ose run --release 13`: the plain table as the older executable printed it (the five G1UYL0 author logs, one
# banner each, 13.0; decisions section 9). Only the plain table has a witnessed older layout.
RELEASE_13 = 13


def release_refusal(it, what):
    """Under `--release 13` every display other than the plain table refuses: no log shows its older layout."""
    return Unsupported(f"summarize {what} under --release {it.release}: only the plain table has a witnessed layout")


def g9(x):
    return gnum(x, 9)


def pctile(xs, p):
    """Percentile as summarize reports it (unweighted).

    With n sorted values and P = n*p/100: if P is a whole number the result
    is the mean of the P-th and (P+1)-th values, otherwise the ceil(P)-th.
    """
    n = len(xs)
    P = n * p / 100.0
    i = int(np.floor(P))
    if abs(P - round(P)) < 1e-12 and 1 <= round(P) < n:
        i = int(round(P))
        return (xs[i - 1] + xs[i]) / 2.0
    k = int(np.ceil(P))
    k = min(max(k, 1), n)
    return xs[k - 1]


def moments(x):
    n = len(x)
    if n and np.all(x == x[0]):
        # Identical values: the mean is that value and the spread is exactly 0. np.mean([3.3]*3)
        # is 1 ulp off 3.3, which would print an sd of 5.44e-16 and a skewness for no spread.
        return n, float(x[0]), 0.0
    mean = float(np.mean(x)) if n else M.SYSMISS
    if n > 1:
        d = x - mean
        var = float(np.sum(d * d) / (n - 1))
    else:
        var = M.SYSMISS if n == 0 else 0.0
    return n, mean, var


def weighted_results(x, weights, kind):
    """Compute sample moments for one variable's complete, positive-weight rows.

    Frequency weights represent repeated rows. Their sum is the sample size.
    Analytic weights scale to sum to the number of rows. The weighted squared
    deviations then use that sample size minus one as the divisor. The reported
    weight and weighted total use the original weights for both kinds.
    """
    total = float(np.sum(weights))
    if not np.isfinite(total) or total > M.MAXDOUBLE:
        raise Unsupported("summarize weight total outside the numeric range")
    if kind == "fweight" and total >= 2**53:
        raise Unsupported("summarize frequency total outside the exact integer range")
    n = len(x) if kind == "aweight" else int(total)
    result = {"N": float(n), "sum_w": total, "sum": 0.0}
    if not n:
        return result
    shares = weights / total
    mean = float(np.dot(shares, x))
    with np.errstate(over="ignore", invalid="ignore"):
        var = float(np.dot(shares, (x - mean) ** 2) * (n / (n - 1))) if n > 1 else M.SYSMISS
        weighted_sum = mean * total
    calculated = (mean, weighted_sum, var) if n > 1 else (mean, weighted_sum)
    if any(not np.isfinite(value) or abs(value) > M.MAXDOUBLE for value in calculated):
        raise Unsupported("summarize weighted moments outside the numeric range")
    result.update(mean=mean, Var=var, sd=float(np.sqrt(var)) if n > 1 else M.SYSMISS,
                  min=float(x.min()), max=float(x.max()), sum=weighted_sum)
    return result


def _name_width(name):
    return sum(2 if east_asian_width(c) in ("W", "F") else 1 for c in name)


NUMERIC_TAIL = re.compile(r"[0-9]{2,}[A-Za-z]?$")
NUMERIC_TAIL_MAX = 4


def _numeric_tail_floor(name, cmd):
    """Shortest suffix a name's numeric tail needs: two or more final digits and at most one letter after.

    All ten admitted author labels with such a tail (UYWSDC do-file line 220 x4, 93GQFW x3, G1UYL0, K9JONG
    x2; a 26-character name ending 190 prints as eight characters, ~ and 190) keep the whole tail,
    with or without a column sharing the ten-character head. A lone final digit and a digit run followed by
    two letters are witnessed with the landed rule (the 261 offline rows; 93GQFW log line 45): floor 1.
    Unwitnessed and refused: a tail longer than four characters (the landed label is the refuted kind and
    the whole-tail label is a guess) and any numeric tail outside summarize (ranksum prints no such name in
    the admitted logs).
    """
    tail = NUMERIC_TAIL.search(name)
    if not tail:
        return 1
    if len(tail[0]) > NUMERIC_TAIL_MAX:
        raise Unsupported(f"{cmd}: abbreviation of variable {name} with a numeric tail longer than "
                          f"{NUMERIC_TAIL_MAX} characters")
    if cmd != "summarize":
        raise Unsupported(f"{cmd}: abbreviation of variable {name} ending in a numeric tail")
    return len(tail[0])


def summary_name(name, dataset_names, width=NAME_WIDTH, cmd="summarize"):
    """Keep the shortest suffix that distinguishes the name among every dataset column.

    first-ten~last unless another column shares that prefix and suffix, then first-nine~last-two,
    and so on (5T2U2K appendix command 59; HNPXO1 table 8 shows the second suffix character;
    261 offline rows). A numeric tail of two or more digits (and one letter) is kept whole whatever the
    other columns are (see _numeric_tail_floor); skipped shorter suffixes still stop at a short collision.
    Unsupported when a colliding column is short enough to print whole, for long non-ASCII names, for
    numeric tails over four characters and for numeric tails in ranksum: none has a witnessed rendering. `ranksum` uses
    the same rule at widths 12 and 8 (EX9SDT Appendix log, sixteen blocks).
    """
    if _name_width(name) <= width:
        return name
    if not name.isascii():
        raise Unsupported(f"{cmd}: abbreviation of non-ASCII variable name {name}")
    floor = _numeric_tail_floor(name, cmd)
    for suffix in range(1, width - 1):
        prefix, tail = name[:width - 1 - suffix], name[-suffix:]
        collisions = [other for other in dataset_names
                      if other != name and other.startswith(prefix) and other.endswith(tail)]
        if not collisions and suffix >= floor:
            return prefix + "~" + tail
        if any(_name_width(other) <= width for other in collisions):
            break
    raise Unsupported(f"{cmd}: cannot abbreviate variable {name} unambiguously")


def summary_separator(options, default=5):
    try:
        interval = int(options.get("separator", default))
    except (ValueError, TypeError):
        raise StataError("invalid separator", 198) from None
    if interval < 0:
        raise StataError("invalid separator", 198)
    return interval


def summary_number(value):
    if 1e7 <= abs(value) < M.SYSMISS:
        return f"{value:.2e}"
    return g9(value)


def center(s, w):
    pad = w - len(s)
    if pad <= 0:
        return s
    return " " * (pad // 2) + s


def wrap_title(s, w):
    if len(s) <= w:
        return [s]
    out = []
    while len(s) > w:
        k = s.rfind(" ", 0, w + 1)
        if k <= 0:
            k = w
        out.append(s[:k].rstrip())
        s = s[k:].lstrip()
    if s:
        out.append(s)
    return out


@command("summarize", 2)
def cmd_summarize(it, rest):
    p = parse_standard(rest, using=False)
    o = opt_lookup(p.options, "Detail MEANonly Format SEParator()")
    if it.by is not None and p.in_:
        raise StataError("in may not be combined with by", 190)
    names = it.ds.expand_varlist(p.varlist.split()) if p.varlist.strip() else it.ds.names()
    mask = row_mask(it, p)
    kind = None
    weights = None
    if p.weight:
        kind, expression = p.weight
        if kind in ("iw", "iweight"):
            return _iweight_mean(it, names if p.varlist.strip() else [], o, mask, expression)
        if kind not in ("aw", "aweight", "fw", "fweight"):
            raise Unsupported(f"summarize with {kind} weights")
        if "detail" in o:
            raise Unsupported("summarize, detail with weights")
        kind = "aweight" if kind in ("aw", "aweight") else "fweight"
        weights = eval_expr(it, expression)
        if weights.dtype == object:
            raise StataError("type mismatch", 109)
        selected = weights[mask & (weights < M.SYSMISS)]
        if np.any(selected < 0):
            raise StataError("negative weights", 402)
        if kind == "fweight" and np.any(selected != np.floor(selected)):
            raise StataError("frequency weights must be integers", 401)
        mask &= (weights > 0) & (weights < M.SYSMISS)
    if it.by is None:
        display = not it.quiet and "meanonly" not in o
        if display and it.release == RELEASE_13 and (kind is not None or o):
            raise release_refusal(it, "with weights or options")
        if display and kind is not None:
            if (kind != "aweight" or it.linesize() != 117 or o or not names
                    or any(len(name) > 12 for name in names)):
                raise Unsupported("summarize weighted display layout")
        if display and "format" in o:
            raise Unsupported("summarize, format")
        separator = summary_separator(o) if display else 5
        rows = _summarize(it, names, o, mask, weights, kind, slice(None))
        if display and "detail" not in o:
            for line in _summary_lines(rows, it.ds.names(), analytic=kind == "aweight",
                                       separator=separator, release=it.release):
                it.print(line)
        return

    if not it.by.starts:
        it.r = {"N": 0.0, "sum_w": 0.0, "sum": 0.0}
        return
    slices = [slice(start, end) for start, end in zip(it.by.starts, it.by.ends)]
    if it.quiet:
        for group in slices:
            _summarize(it, names, o, mask, weights, kind, group)
        return
    if it.release == RELEASE_13:
        raise release_refusal(it, "by group display")
    if kind is not None or o or it.linesize() != 80 or len(it.by.keys) != 1 or len(names) != 1:
        raise Unsupported("summarize grouped display layout")
    key = it.ds.find(it.by.keys[0])
    if key.isstr or key.vlabel:
        raise Unsupported("summarize grouped key display")
    levels = key.data[it.by.starts]
    require_integer_format(key, levels, "summarize group label")
    if not np.all((np.abs(levels) < 1e7) & (levels == np.floor(levels))):
        raise Unsupported("summarize grouped key display")
    label = summary_name(names[0], it.ds.names())
    lines = []
    for level, group in zip(levels, slices):
        rows = _summarize(it, names, o, mask, weights, kind, group)
        lines.extend(("", "-" * 79, f"-> {key.name} = {int(level)}"))
        lines.extend(_summary_lines(rows, it.ds.names(), grouped_name=label))
    for line in lines:
        it.print(line)
    it.print("")


IWEIGHT_UNPINNED = ("importance-weight summarize returns only r(mean); the other results have no "
                    "reference output")


def _iweight_mean(it, names, o, mask, expression):
    """`quietly summarize x [iweight=w] [if] [in]` for one numeric variable: r(mean) only.

    The mean is sum(w*x) / sum(w) over rows with a usable x. It is the weighted mean
    every weight type shares. Reference evidence: the radius-arm markers of the deposited
    HNPXO1 Figure A2 come from the importance-weighted means of 1,003 unequally weighted controls
    for each of ten covariates.
    Zero weights add nothing to either sum, so the mean does not depend on how they
    are counted. Everything else an importance-weight summary returns (N, sum_w, sum,
    Var, sd, min, max) has no reference output and is refused when read, as is every
    form without one: a printed table, detail, by:, several variables, a missing or
    negative weight on a usable row, and a sample with no weight.
    """
    if it.by is not None:
        raise Unsupported("summarize with iweights under by")
    if "detail" in o:
        raise Unsupported("summarize, detail with weights")
    if not it.quiet:
        raise Unsupported("summarize weighted display layout")
    if o:
        raise Unsupported("summarize with iweights and options")
    if len(names) != 1:
        raise Unsupported("summarize with iweights on other than one variable")
    weights = eval_expr(it, expression)
    if weights.dtype == object:
        raise StataError("type mismatch", 109)
    v = it.ds.find(names[0])
    if v.isstr:
        raise Unsupported("summarize with iweights on a string variable")
    usable = mask & (v.data < M.SYSMISS)
    x, w = v.data[usable], weights[usable]
    if np.any(~np.isfinite(w) | (w >= M.SYSMISS)):
        raise Unsupported("summarize with iweights and a missing weight on a usable row")
    if np.any(w < 0):
        raise Unsupported("summarize with iweights and a negative weight")
    positive = w > 0
    x, w = x[positive], w[positive]
    if not w.size:
        raise Unsupported("summarize with iweights and no positive weight total")
    try:
        total = math.fsum(w)
    except OverflowError:
        raise Unsupported("summarize weight total outside the numeric range") from None
    if total > M.MAXDOUBLE:
        raise Unsupported("summarize weight total outside the numeric range")
    if np.all(x == x[0]):
        mean = float(x[0])  # as `moments`: the weighted mean of identical values is that value, not 1 ulp off it
    else:
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            products = w * x
        # fsum cannot recover information lost when individual products overflow or underflow.
        if np.any(~np.isfinite(products) | ((x != 0) & (np.abs(products) < np.finfo(np.float64).tiny))):
            raise Unsupported("summarize weighted products outside the numeric range")
        try:
            mean = math.fsum(products) / total
        except OverflowError:
            raise Unsupported("summarize weighted sum outside the numeric range") from None
    if not np.isfinite(mean) or abs(mean) > M.MAXDOUBLE:
        raise Unsupported("summarize weighted moments outside the numeric range")
    it.r = {"mean": mean, "_unpinned": {key: IWEIGHT_UNPINNED for key in
                                        ("N", "sum_w", "sum", "Var", "sd", "min", "max")}}


def _summarize(it, names, o, mask, weights, kind, group):
    mask = mask[group]
    if "detail" in o:
        for n in names:
            _detail(it, n, mask, group)
        return
    rows = []
    for n in names:
        v = it.ds.find(n)
        if v.isstr:
            it.r = {"N": 0.0, "sum_w": 0.0, "sum": 0.0}
        else:
            values = v.data[group][mask]
            valid = values < M.SYSMISS
            x = values[valid]
            if weights is not None:
                it.r = weighted_results(x, weights[group][mask][valid], kind)
            else:
                k, mean, var = moments(x)
                it.r = {"N": float(k), "sum_w": float(k), "sum": float(np.sum(x))}
                if k:
                    it.r.update(mean=mean, Var=var, sd=float(np.sqrt(var)) if k > 1 else M.SYSMISS,
                                min=float(x.min()), max=float(x.max()))
        rows.append((n, it.r))
    return rows


def _summary_lines(rows, dataset_names, *, analytic=False, grouped_name=None, separator=5, release=None):
    older = release == RELEASE_13  # plain table only: callers refuse every other display first
    if analytic:
        header = "    Variable |     Obs      Weight        Mean   Std. Dev.       Min        Max"
        rule = "-------------+" + "-" * 65
    elif older:
        header = "    Variable |       Obs        Mean    Std. Dev.       Min        Max"
        rule = "-------------+" + "-" * 56
    else:
        header = "    Variable |        Obs        Mean    Std. dev.       Min        Max"
        rule = "-------------+" + "-" * 57
    witnessed = analytic or grouped_name is not None
    obs_width = 11 if analytic else 12
    widths = (12, obs_width, 11, 11)
    lines = ["", header, rule]
    for i, (name, result) in enumerate(rows):
        n = int(result["N"])
        if witnessed and n < 2:
            raise Unsupported("summarize display with fewer than two usable observations")
        # Every open table with more than five rows (5T2U2K plain, R7RYIV weighted) rules off each five.
        if separator and i and i % separator == 0:
            lines.append(rule)
        if grouped_name is not None:
            name = grouped_name
        else:
            name = summary_name(name, dataset_names)

        count = str(n) if older else f"{n:,}"
        # The older count field is one column narrower, ending under `Obs` (every G1UYL0 row: `|       196`).
        count_width = 8 if analytic else 10 if older else 11
        if (witnessed or older) and len(count) > count_width - (1 if older else 0):
            raise Unsupported("summarize observation count outside the witnessed field width")
        line = " " * (NAME_WIDTH - _name_width(name)) + f"{name} |{count:>{count_width}}"
        if analytic:
            weight = g9(result["sum_w"])
            if "e" in weight:
                raise Unsupported("summarize scientific notation in the analytic-weight column")
            line += weight.rjust(12)
        if n:
            values = [result[key] for key in ("mean", "sd", "min", "max")]
            if witnessed and any(not np.isfinite(value) or abs(value) > M.MAXDOUBLE for value in values):
                raise Unsupported("summarize display outside the numeric range")
            number = summary_number if grouped_name is not None else g9
            cells = [number(value) for value in values]
            if analytic and any("e" in cell for cell in cells):
                raise Unsupported("summarize scientific notation in the analytic-weight table")
            if witnessed and any(len(cell) > width for cell, width in zip(cells, widths)):
                raise Unsupported("summarize numeric display outside the witnessed field widths")
            line += "".join(cell.rjust(width) for cell, width in zip(cells, widths))
        lines.append(line)
    return lines


def _detail(it, name, mask, group):
    v = it.ds.find(name)
    if v.isstr:
        raise Unsupported("summarize, detail on a string variable")
    values = v.data[group][mask]
    x = np.sort(values[values < M.SYSMISS])
    n, mean, var = moments(x)
    title = v.label or name
    it.print("")
    # Long titles wrap; one published log pins the width to 46..50 columns.
    for t in wrap_title(title, TITLE_WRAP):
        it.print(center(t, 61))
    it.print("-" * 61)
    if n == 0:
        it.print("no observations")
        it.r = {"N": 0.0, "sum_w": 0.0, "sum": 0.0}
        return
    sd = float(np.sqrt(var))
    d = x - mean
    m2 = float(np.mean(d ** 2))
    skew = float(np.mean(d ** 3) / m2 ** 1.5) if m2 > 0 else M.SYSMISS
    kurt = float(np.mean(d ** 4) / m2 ** 2) if m2 > 0 else M.SYSMISS
    ps = {q: pctile(x, q) for q in (1, 5, 10, 25, 50, 75, 90, 95, 99)}
    small = list(x[:4]) + [None] * (4 - min(4, n))
    large = list(x[-4:]) if n >= 4 else list(x) + [None] * (4 - n)
    f = lambda z: g9(z) if z is not None else ""
    W = lambda s, w: f"{s:>{w}}"
    it.print("      Percentiles      Smallest")
    it.print(f" 1%{W(f(ps[1]), 13)}{W(f(small[0]), 15)}")
    it.print(f" 5%{W(f(ps[5]), 13)}{W(f(small[1]), 15)}")
    it.print(f"10%{W(f(ps[10]), 13)}{W(f(small[2]), 15)}       Obs         {W(f'{n:,}', 11)}")
    it.print(f"25%{W(f(ps[25]), 13)}{W(f(small[3]), 15)}       Sum of wgt. {W(f'{n:,}', 11)}")
    it.print("")
    it.print(f"50%{W(f(ps[50]), 13)}{'':15}       Mean        {W(g9(mean), 11)}")
    it.print(f"{'':24}Largest       Std. dev.   {W(g9(sd) if n > 1 else '.', 11)}")
    lg = large[-4:] if n >= 4 else large
    it.print(f"75%{W(f(ps[75]), 13)}{W(f(lg[0]), 15)}")
    it.print(f"90%{W(f(ps[90]), 13)}{W(f(lg[1]), 15)}       Variance    {W(g9(var) if n > 1 else '.', 11)}")
    it.print(f"95%{W(f(ps[95]), 13)}{W(f(lg[2]), 15)}       Skewness    {W(g9(skew), 11)}")
    it.print(f"99%{W(f(ps[99]), 13)}{W(f(lg[3]), 15)}       Kurtosis    {W(g9(kurt), 11)}")
    it.r = {"N": float(n), "sum_w": float(n), "mean": mean, "Var": var, "sd": sd, "skewness": skew,
            "kurtosis": kurt, "sum": float(np.sum(x)), "min": float(x[0]), "max": float(x[-1])}
    for q in ps:
        it.r[f"p{q}"] = float(ps[q])
