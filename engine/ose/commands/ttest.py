"""Equal-variance two-sample t tests and paired t tests of two numeric variables.

See docs/estimators/ttest.md for sources, supported syntax, and independent checks.
"""
import math

import numpy as np
from scipy import stats as SS

from .. import missing as M
from ..errors import Unsupported
from ..fmt import gnum
from ..interp import command
from ..macro import NAME
from ..syntax import opt_lookup, parse_standard
from ..table import abbrev, cut_label
from .data import row_mask
from .fmtconfirm import require_integer_format

RULE = "-" * 78
MID = "---------+" + "-" * 68


def _g(x):
    return gnum(x, 9)


def _ci(n, m, sd, level):
    """(se, lo, hi) of a mean with a t interval on n-1 degrees of freedom."""
    se = sd / math.sqrt(n)
    h = float(SS.t.ppf(1 - (1 - level / 100.0) / 2, n - 1)) * se
    return se, m - h, m + h


def _moments(x):
    """(n, plain-double mean, sum of squared deviations from that mean)."""
    n = len(x)
    m = float(np.mean(x))
    return n, m, float(np.sum((x - m) ** 2))


def _row_of(n, m, ss, level):
    sd = float(np.sqrt(ss / (n - 1)))
    return (n, m, sd) + _ci(n, m, sd, level)


def _mean_row(x, level):
    return _row_of(*_moments(x), level)


def _merge(parts):
    """n, mean and sum of squares of the pooled sample from each group's own (n, mean, sum of squares):
    mean = sum(n_g m_g) / n, SS = sum(SS_g + n_g (m_g - mean)^2). Not a pass over the pooled rows: the two differ in
    the last bits, and where every value agrees to those bits the printed sd is that difference (an open witness
    prints the merged cells)."""
    n = 0
    for k, _, _ in parts:
        n += k
    t = 0.0
    for k, m, _ in parts:
        t += k * m
    m = t / n
    ss = 0.0
    for k, mg, q in parts:
        ss += q + k * (mg - m) ** 2
    return n, m, ss


def ttest_by_stats(x, g, level=95.0):
    """Two groups of g (ascending). Returns a dict of the printed and stored quantities.

    Each group and the combined sample: mean, sd with n-1, se = sd/sqrt(n), t interval on n-1 df. The combined row is
    the two groups' (n, mean, sum of squares) merged, see _merge.
    Difference mean(g1) - mean(g2): pooled variance ((n1-1)s1^2 + (n2-1)s2^2)/(n1+n2-2), se = sp*sqrt(1/n1+1/n2),
    t = diff/se on n1+n2-2 df; one- and two-sided p from Student's t."""
    parts = [_moments(x[g == lev]) for lev in np.unique(g)]
    rows = [(float(lev),) + _row_of(*part, level) for lev, part in zip(np.unique(g), parts)]
    comb = _row_of(*_merge(parts), level)
    (_, n1, m1, s1, *_), (_, n2, m2, s2, *_) = rows
    df = n1 + n2 - 2
    sp = math.sqrt(((n1 - 1) * s1 * s1 + (n2 - 1) * s2 * s2) / df)
    se = sp * math.sqrt(1.0 / n1 + 1.0 / n2)
    diff = m1 - m2
    h = float(SS.t.ppf(1 - (1 - level / 100.0) / 2, df)) * se
    t = diff / se
    return {"rows": rows, "comb": comb, "diff": diff, "se": se, "lo": diff - h, "hi": diff + h, "t": t, "df": df,
            "sp": sp, "p_l": float(SS.t.cdf(t, df)), "p_u": float(SS.t.sf(t, df)),
            "p": float(2 * SS.t.sf(abs(t), df))}


def _row(lab, n, m, se, sd, lo, hi):
    return f"{lab:>8} |{n:>8,}{_g(m):>12}{_g(se):>12}{_g(sd):>12}{_g(lo):>12}{_g(hi):>12}"


def print_ttest(it, labs, st):
    it.print("")
    it.print("Two-sample t test with equal variances")
    it.print(RULE)
    it.print("   Group |     Obs        Mean    Std. err.   Std. dev.   [95% conf. interval]")
    it.print(MID)
    for lab, (_, n, m, sd, se, lo, hi) in zip(labs, st["rows"]):
        it.print(_row(lab, n, m, se, sd, lo, hi))
    it.print(MID)
    N, mc, sdc, sec, loc, hic = st["comb"]
    it.print(_row("Combined", N, mc, sec, sdc, loc, hic))
    it.print(MID)
    it.print(f"    diff |{'':8}{_g(st['diff']):>12}{_g(st['se']):>12}{'':12}{_g(st['lo']):>12}{_g(st['hi']):>12}")
    it.print(RULE)
    left = f"    diff = mean({labs[0]}) - mean({labs[1]})"
    right = f"t = {st['t']:8.4f}"
    it.print(left + right.rjust(78 - len(left)))
    it.print(f"H0: diff = 0{'Degrees of freedom = ':>58}{st['df']:8.0f}")
    it.print("")
    it.print("    Ha: diff < 0                 Ha: diff != 0                 Ha: diff > 0")
    it.print(f" Pr(T < t) = {st['p_l']:6.4f}         Pr(|T| > |t|) = {st['p']:6.4f}          Pr(T > t) = {st['p_u']:6.4f}")


def _paired_label(name, names):
    """Try the eight-column abbreviations in decreasing prefix length."""
    width = 8
    if len(name) <= width:
        return name
    for suffix in range(1, width - 1):
        head, tail = name[:width - 1 - suffix], name[-suffix:]
        if not any(other != name and other.startswith(head) and other.endswith(tail) for other in names):
            return head + "~" + tail
    return cut_label(name, width)


def _print_paired(it, a, b, rows, st):
    names = it.ds.names()
    it.print("")
    it.print("Paired t test")
    it.print(RULE)
    it.print("Variable |     Obs        Mean    Std. err.   Std. dev.   [95% conf. interval]")
    it.print(MID)
    for name, (n, mean, sd, se, lo, hi) in zip((a, b), rows[:2]):
        it.print(_row(_paired_label(name, names), n, mean, se, sd, lo, hi))
    it.print(MID)
    n, mean, sd, se, lo, hi = rows[2]
    it.print(_row("diff", n, mean, se, sd, lo, hi))
    it.print(RULE)
    left = f"     mean(diff) = mean({abbrev(a, 16)} - {abbrev(b, 16)})"
    it.print(f"{left:66}t = {st['t']:8.4f}")
    it.print(f"{' H0: mean(diff) = 0':49}Degrees of freedom = {st['df_t']:8.0f}")
    it.print("")
    it.print(" Ha: mean(diff) < 0           Ha: mean(diff) != 0           Ha: mean(diff) > 0")
    it.print(f" Pr(T < t) = {st['p_l']:6.4f}         Pr(|T| > |t|) = {st['p']:6.4f}          Pr(T > t) = {st['p_u']:6.4f}")


def _paired_test(it, p, a, b):
    if not NAME.fullmatch(a) or not NAME.fullmatch(b):
        raise Unsupported("ttest requires two variable names for a paired test")
    if p.options:
        raise Unsupported("ttest paired form with options")
    a, b = it.ds.find(a), it.ds.find(b)
    if a.isstr or b.isstr:
        raise Unsupported("ttest paired form on a string variable")
    mask = row_mask(it, p) & (a.data < M.SYSMISS) & (b.data < M.SYSMISS)
    x, y = a.data[mask], b.data[mask]
    n = len(x)
    if n < 2:
        raise Unsupported("ttest with fewer than two complete pairs")
    df = n - 1
    with np.errstate(over="ignore", invalid="ignore"):
        first, second, diff = (_mean_row(values, 95.0) for values in (x, y, x - y))
    _, mean, sd, se, _, _ = diff
    if not all(math.isfinite(v) and abs(v) <= M.MAXDOUBLE for row in (first, second, diff) for v in row):
        raise Unsupported("ttest paired moments outside the numeric range")
    if se == 0:
        raise Unsupported("ttest paired form with zero standard error")
    t = mean / se
    st = {"N_1": float(n), "N_2": float(n), "mu_1": first[1], "mu_2": second[1],
          "sd_1": first[2], "sd_2": second[2], "sd": sd, "se": se, "t": t, "df_t": float(df),
          "p_l": float(SS.t.cdf(t, df)), "p": float(2 * SS.t.sf(abs(t), df)), "p_u": float(SS.t.sf(t, df)),
          "level": 95.0}
    _print_paired(it, a.name, b.name, (first, second, diff), st)
    it.r = st


GROUP_W = 8


def _group_labels(it, gv, levs):
    """The text of each group in the first column: its value label, else the integer."""
    if not gv.vlabel:
        require_integer_format(gv, levs, "ttest group label")
        labs = []
        for lev in levs:
            if not float(lev).is_integer() or len(str(int(lev))) > GROUP_W:
                raise Unsupported("ttest, by() group value that is not a short integer (label not witnessed)")
            labs.append(str(int(lev)))
        return labs
    # An open witness prints short labels here, right-aligned in the same 8 columns as an integer. A label
    # wider than the column, a level without a label, or text beyond ASCII has no witness: refuse, never cut.
    tab = it.ds.value_labels.get(gv.vlabel)
    if tab is None:
        raise Unsupported("ttest, by() variable whose value-label set is not in the data (group label not witnessed)")
    labs = []
    for lev in levs:
        text = tab.get(float(lev)) if float(lev).is_integer() else None
        if not text:
            raise Unsupported("ttest, by() group value without a value label (group label not witnessed)")
        if len(text) > GROUP_W or not text.isascii() or not text.isprintable():
            raise Unsupported(f"ttest, by() value label wider than {GROUP_W} characters or not plain ASCII "
                              "(cut rule not witnessed)")
        labs.append(text)
    return labs


@command("ttest")
def cmd_ttest(it, rest):
    p = parse_standard(rest, using=False)
    if p.exp is not None:
        raise Unsupported("ttest one-sample form")
    if p.weight:
        raise Unsupported("ttest with weights")
    if it.by_rows is not None or it.by is not None:
        raise Unsupported("by: ttest")
    # Only the command head decides the form. The if clause can contain its own equality test.
    a, eq, b = p.varlist.partition("==")
    if eq:
        return _paired_test(it, p, a.strip(), b.strip())
    if "=" in p.varlist:
        raise Unsupported("ttest with an invalid comparison")
    o = opt_lookup(p.options, "BY() UNEqual Welch Level() REVerse")
    if set(o) != {"by"}:
        raise Unsupported("ttest without by(), or with unequal, welch, level() or reverse (layout not witnessed)")
    names = it.ds.expand_varlist(p.varlist.split()) if p.varlist.strip() else []
    gnames = it.ds.expand_varlist(str(o["by"]).split())
    if len(names) != 1 or len(gnames) != 1:
        raise Unsupported("ttest with several variables or by() variables")
    v, gv = it.ds.find(names[0]), it.ds.find(gnames[0])
    if v.isstr or gv.isstr:
        raise Unsupported("ttest on or by a string variable")
    mask = row_mask(it, p) & (v.data < M.SYSMISS) & (gv.data < M.SYSMISS)
    x, g = v.data[mask], gv.data[mask]
    levs = np.unique(g)
    if len(levs) != 2:
        raise Unsupported(f"ttest, by() with {len(levs)} groups (error text not witnessed)")
    labs = _group_labels(it, gv, levs)
    if min(int(np.sum(g == lev)) for lev in levs) < 2:
        raise Unsupported("ttest, a group with fewer than two observations (output not witnessed)")
    st = ttest_by_stats(x, g)
    print_ttest(it, labs, st)
    (_, n1, m1, s1, *_), (_, n2, m2, s2, *_) = st["rows"]
    it.r = {"N_1": float(n1), "N_2": float(n2), "mu_1": m1, "mu_2": m2, "sd_1": s1, "sd_2": s2,
            "sd": st["comb"][2], "se": st["se"], "t": st["t"], "df_t": float(st["df"]), "p_l": st["p_l"],
            "p": st["p"], "p_u": st["p_u"], "level": 95.0}
