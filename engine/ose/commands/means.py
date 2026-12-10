"""ameans: arithmetic, geometric and harmonic means with confidence intervals.

Witnessed by 3EDO2Y (doi:10.7910/DVN/3EDO2Y; the log is pinned in its case file): nine by-prefixed `ameans`
calls, 45 tables, one variable each, values 1..5. Behaviour not witnessed is refused (Unsupported):
several variables, level(), weights, a value <= 0, one observation, a string variable, an empty `if` subset.
`mean v [if], over(g)` (same log, nine calls): see the second half of this file. See docs/estimators/ameans.md.
"""
import numpy as np
from scipy import stats as SS

from .. import missing as M
from ..errors import Unsupported
from ..fmt import gnum
from ..interp import command
from ..syntax import opt_lookup, parse_standard
from ..table import abbrev
from .byprefix import key_text
from .data import row_mask

NAMEW = 12


def ameans_stats(x, level=95.0):
    """(n, [(mean, lo, hi) for arithmetic, geometric, harmonic]) for positive x; None entries for n == 0.

    Arithmetic: mean +- t(n-1) * sd/sqrt(n). Geometric: the same on ln x, exponentiated. Harmonic: the same on
    1/x, then inverted (so the ends swap)."""
    n = len(x)
    if n == 0:
        return n, None
    t = SS.t.ppf(1 - (1 - level / 100.0) / 2, n - 1)

    def ci(z):
        m = float(np.mean(z))
        se = float(np.sqrt(np.sum((z - m) ** 2) / (n - 1)) / np.sqrt(n))
        return m, t * se

    ma, ha = ci(x)
    ml, hl = ci(np.log(x))
    mi, hi = ci(1.0 / x)
    return n, [(ma, ma - ha, ma + ha),
               (float(np.exp(ml)), float(np.exp(ml - hl)), float(np.exp(ml + hl))),
               (1.0 / mi, 1.0 / (mi + hi), 1.0 / (mi - hi))]


def _g(x):
    return gnum(x, 9)


def print_ameans(it, name, n, st):
    it.print("")
    it.print("    Variable |    Type             Obs        Mean       [95% Conf. Interval]")
    it.print("-------------+---------------------------------------------------------------")
    nm = abbrev(name, NAMEW)
    for k, typ in enumerate(("Arithmetic", "Geometric", "Harmonic")):
        lead = f"{nm:>12}" if k == 0 else " " * 12
        if st is None:
            vals = [".", ".", "."]
        else:
            vals = [_g(v) for v in st[k]]
        it.print(f"{lead} | {typ:>10}{n:>13,}{vals[0]:>12}{vals[1]:>16}{vals[2]:>11} ")
    it.print("-" * 77)


@command("ameans", 2)
def cmd_ameans(it, rest):
    p = parse_standard(rest, using=False)
    o = opt_lookup(p.options, "Level()")
    if o:
        raise Unsupported("ameans, level() (header text not witnessed)")
    if p.weight:
        raise Unsupported("ameans with weights")
    names = it.ds.expand_varlist(p.varlist.split()) if p.varlist.strip() else []
    if len(names) != 1:
        raise Unsupported("ameans with no variable or several variables (table layout with more than one variable not witnessed)")
    v = it.ds.find(names[0])
    if v.isstr:
        raise Unsupported("ameans on a string variable")
    mask = row_mask(it, p)
    if it.by_rows is not None:
        if p.in_:
            raise Unsupported("by: ameans with in range")
        mask &= it.by_rows
        if not mask.any():
            raise Unsupported("by: ameans where no observation of the group passes the if (not witnessed)")
    elif not mask.any():
        raise Unsupported("ameans with no observation passing the if (error text not witnessed)")
    x = v.data[mask]
    x = x[x < M.SYSMISS]
    if len(x) and x.min() <= 0:
        raise Unsupported("ameans with a value <= 0 (geometric and harmonic means not witnessed)")
    if len(x) == 1:
        raise Unsupported("ameans with one observation (interval not witnessed)")
    n, st = ameans_stats(x)
    print_ameans(it, v.name, n, st)
    it.r = {"N": float(n)}
    if st is not None:
        (ma, la, ua), (mg, lg, ug), (mh, lh, uh) = st
        it.r.update({"mean": ma, "lb": la, "ub": ua, "mean_g": mg, "lb_g": lg, "ub_g": ug,
                     "mean_h": mh, "lb_h": lh, "ub_h": uh})


# --- mean, over() ----------------------------------------------------------------------------------------------
# 3EDO2Y: nine `mean v [if ...], over(g)` blocks. Standard error sqrt(S/(n(n-1))) of each group, t on
# N-1 degrees of freedom with N the whole estimation sample (checked against 3EDO2Y to 7 digits: halfwidth/se equals
# t(.975, N-1), not t(n_g-1) and not t(N-groups)).

MEAN_LEFT = 34
MEAN_ROWS = "       Mean   Std. Err.     [95% Conf. Interval]"


def mean_over_stats(x, g, level=95.0):
    """(N, [(level value, n, mean, se, lo, hi)]) for the groups of g in ascending order; x, g without missing."""
    N = len(x)
    t = SS.t.ppf(1 - (1 - level / 100.0) / 2, N - 1)
    out = []
    for lev in np.unique(g):
        xs = x[g == lev]
        n = len(xs)
        m = float(np.mean(xs))
        se = float(np.sqrt(np.sum((xs - m) ** 2) / (n * (n - 1))))
        out.append((float(lev), n, m, se, m - t * se, m + t * se))
    return N, out


@command("mean", 4)
def cmd_mean(it, rest):
    p = parse_standard(rest, using=False)
    o = opt_lookup(p.options, "OVER() Level() VCE() NOLabel")
    if set(o) != {"over"}:
        raise Unsupported("mean without over(), or with level(), vce() or nolabel (layout not witnessed)")
    if p.weight:
        raise Unsupported("mean with weights")
    if it.by_rows is not None or it.by is not None:
        raise Unsupported("by: mean")
    names = it.ds.expand_varlist(p.varlist.split()) if p.varlist.strip() else []
    overs = it.ds.expand_varlist(str(o["over"]).split())
    if len(names) != 1 or len(overs) != 1:
        raise Unsupported("mean with several variables or over() variables (layout not witnessed)")
    v, gv = it.ds.find(names[0]), it.ds.find(overs[0])
    if v.isstr or gv.isstr:
        raise Unsupported("mean on or over a string variable")
    if len(v.name) < 13 or len(v.name) > 22:
        raise Unsupported(f"mean, over(): variable name of {len(v.name)} characters (name column pinned for 13 to 22)")
    mask = row_mask(it, p) & (v.data < M.SYSMISS) & (gv.data < M.SYSMISS)
    if not mask.any():
        raise Unsupported("mean with no observation (error text not witnessed)")
    x, g = v.data[mask], gv.data[mask]
    N, rows = mean_over_stats(x, g)
    if any(r[1] < 2 for r in rows):
        raise Unsupported("mean, over(): a group of one observation (standard error not witnessed)")
    idx = {float(lev): int(np.nonzero(gv.data == lev)[0][0]) for lev in np.unique(g)}
    labels = [key_text(it, gv.name, idx[row[0]]) for row in rows]
    W = len(v.name)
    it.print("")
    it.print(f"{'Mean estimation':<{MEAN_LEFT}}{'Number of obs':<16}={N:>11,}")
    it.print("")
    for k, label in enumerate(labels, 1):
        it.print(f"    _subpop_{k}: {gv.name} = {label}")
    it.print("")
    it.print("-" * (W + 50))
    it.print(f"{'Over':>{W}} |{MEAN_ROWS}")
    it.print("-" * (W + 1) + "+" + "-" * 48)
    it.print(f"{v.name:>{W}} |")
    for k, (_, n, m, se, lo, hi) in enumerate(rows, 1):
        it.print(f"{'_subpop_' + str(k):>{W}} |{_g(m):>11}{_g(se):>11}{_g(lo):>14}{_g(hi):>12}")
    it.print("-" * (W + 50))
    it.e = {"cmd": "mean", "N": float(N), "df_r": float(N - 1)}
