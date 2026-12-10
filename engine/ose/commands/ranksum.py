"""ranksum: two-sample Wilcoxon rank-sum (Mann-Whitney) test, `ranksum v [if] [in], by(g)`.

Witnessed by EX9SDT (doi:10.7910/DVN/EX9SDT, Replication_Appendix log, file 10871675): sixteen blocks, a 0/1
group variable without value labels, 926 to 947 observations, the asymptotic layout with the note that the exact
p-value is not computed above 200. Everything else is refused (Unsupported) before anything prints: `exact`,
`porder`, weights, the by: prefix, several variables, string variables, a by() variable with value labels or with
values other than 0 and 1, a by() variable name of 12 characters or fewer (the stub width is unwitnessed), a
sample of 200 or fewer (Stata computes the exact p-value there and prints other text). See
docs/estimators/ranksum.md for the algorithm, the number-format rule and the independent check.
"""
import math

import numpy as np
from scipy import stats as SS

from .. import missing as M
from ..errors import Unsupported
from ..fmt import gnum
from ..interp import command
from ..syntax import opt_lookup, parse_standard
from .data import row_mask
from .fmtconfirm import require_integer_format
from .summ import summary_name

STUB = 12            # the by-variable column: right-aligned, name cut to 12 characters
HNAME = 8            # variable names on the H0 line are cut to 8 characters
MIN_N = 201          # the printed note says "sample sizes > 200"


def _cut(name, width, columns):
    """`name` in `width` characters by summarize's rule: first width-1-k characters, '~', last k, with the smallest
    k such that no other dataset column has the same first and last pieces; refused when a colliding column is short
    enough to print whole (unwitnessed). EX9SDT l.1465-1486 and 15 more blocks pin widths 12 and 8."""
    return summary_name(name, columns, width, "ranksum")


def ranksum_stats(x, g):
    """Two groups of g (ascending; the first is group 1). Returns the printed and stored quantities.

    Midranks of the pooled sample (ties share the mean of their ranks). R1 = sum of group-1 ranks, N = n1 + n2,
    E1 = n1 (N+1) / 2, unadjusted variance n1 n2 (N+1) / 12, tie adjustment -n1 n2 S / (12 N (N-1)) with
    S = sum over tie groups of (t^3 - t), z = (R1 - E1) / sqrt(adjusted variance), two-sided normal p
    (Lehmann, Nonparametrics, ch. 1; Hollander and Wolfe, Nonparametric Statistical Methods, ch. 4)."""
    levs = np.unique(g)
    ranks = SS.rankdata(x, method="average")
    n1, n2 = int(np.sum(g == levs[0])), int(np.sum(g == levs[1]))
    N = n1 + n2
    r1 = float(np.sum(ranks[g == levs[0]]))
    r2 = float(np.sum(ranks[g == levs[1]]))
    _, counts = np.unique(x, return_counts=True)
    S = float(np.sum(counts.astype(np.float64) ** 3 - counts))
    e1, e2 = n1 * (N + 1) / 2.0, n2 * (N + 1) / 2.0
    unadj = n1 * n2 * (N + 1) / 12.0
    adj_ties = -n1 * n2 * S / (12.0 * N * (N - 1))
    var = unadj + adj_ties
    z = (r1 - e1) / math.sqrt(var)
    return {"n": (n1, n2), "N": N, "sum": (r1, r2), "exp": (e1, e2), "unadj": unadj, "ties": adj_ties, "var": var,
            "z": z, "p": float(2 * SS.norm.sf(abs(z))), "group1": float(levs[0])}


def _row(lab, n, rs, ex):
    return f"{lab:>{STUB}} |{n:>9}{gnum(rs, 10):>12}{gnum(ex, 10):>12}"


def print_ranksum(it, vname, bname, st):
    """Layout of the sixteen logged blocks. Numbers in automatic %10.0g (at most nine digits plus the point: a
    six-digit rank sum keeps one decimal when it has one, an eight-digit variance none, a five-digit tie
    adjustment three), z in %6.3f, p in %6.4f."""
    columns = it.ds.names()
    stub = _cut(bname, STUB, columns)
    v8, b8 = _cut(vname, HNAME, columns), _cut(bname, HNAME, columns)
    (n1, n2), (r1, r2), (e1, e2) = st["n"], st["sum"], st["exp"]
    it.print("")
    it.print("Two-sample Wilcoxon rank-sum (Mann–Whitney) test")
    it.print("")
    it.print(f"{stub:>{STUB}} |      Obs    Rank sum    Expected")
    it.print("-" * (STUB + 1) + "+" + "-" * 33)
    it.print(_row("0", n1, r1, e1))
    it.print(_row("1", n2, r2, e2))
    it.print("-" * (STUB + 1) + "+" + "-" * 33)
    it.print(_row("Combined", st["N"], r1 + r2, e1 + e2))
    it.print("")
    it.print(f"{'Unadjusted variance':<19}{gnum(st['unadj'], 10):>12}")
    it.print(f"{'Adjustment for ties':<19}{gnum(st['ties'], 10):>12}")
    it.print(" " * 21 + "-" * 10)
    it.print(f"{'Adjusted variance':<19}{gnum(st['var'], 10):>12}")
    it.print("")
    it.print(f"H0: {v8}({b8}==0) = {v8}({b8}==1)")
    it.print(f"{'z =':>12} {st['z']:6.3f}")
    it.print(f"Prob > |z| = {st['p']:6.4f}")
    it.print("")
    it.print("Note: Exact p-value is not computed by default for sample sizes > 200.")
    it.print("      Use option exact to compute it.")


@command("ranksum")
def cmd_ranksum(it, rest):
    p = parse_standard(rest, using=False)
    o = opt_lookup(p.options, "BY() EXact PORder")
    if "exact" in o or "porder" in o:
        raise Unsupported("ranksum with exact or porder (layout not witnessed)")
    if set(o) != {"by"}:
        raise Unsupported("ranksum without by()")
    if p.weight:
        raise Unsupported("ranksum with weights")
    if it.by_rows is not None or it.by is not None:
        raise Unsupported("by: ranksum")
    names = it.ds.expand_varlist(p.varlist.split()) if p.varlist.strip() else []
    gnames = it.ds.expand_varlist(str(o["by"]).split())
    if len(names) != 1 or len(gnames) != 1:
        raise Unsupported("ranksum with several variables or by() variables")
    v, gv = it.ds.find(names[0]), it.ds.find(gnames[0])
    if v.isstr or gv.isstr:
        raise Unsupported("ranksum on or by a string variable")
    if gv.vlabel:
        raise Unsupported("ranksum, by() variable with value labels (group label column not witnessed)")
    if len(gv.name) <= STUB:
        raise Unsupported("ranksum, by() variable name of 12 characters or fewer (stub width not witnessed)")
    mask = row_mask(it, p) & (v.data < M.SYSMISS) & (gv.data < M.SYSMISS)
    x, g = v.data[mask], gv.data[mask]
    levs = np.unique(g)
    require_integer_format(gv, levs, "ranksum group label")
    if len(levs) != 2:
        raise Unsupported(f"ranksum, by() with {len(levs)} groups (error text not witnessed)")
    if [float(a) for a in levs] != [0.0, 1.0]:
        raise Unsupported("ranksum, by() values other than 0 and 1 (group labels not witnessed)")
    if len(x) < MIN_N:
        raise Unsupported(f"ranksum with {len(x)} observations (the exact p-value and its layout are not witnessed)")
    st = ranksum_stats(x, g)
    print_ranksum(it, v.name, gv.name, st)
    it.r = {"N_1": float(st["n"][0]), "N_2": float(st["n"][1]), "z": st["z"], "Var_a": st["var"],
            "group1": st["group1"], "sum_obs": st["sum"][0], "sum_exp": st["exp"][0]}
