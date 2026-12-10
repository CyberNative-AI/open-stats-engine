"""tabout VAR [VAR2] using FILE.tex, replace style(tex) clab(%)  (counts only).

Only the one form the open-list logs show is run: one or two numeric variables without value labels, `replace`,
`style(tex)` and `clab(%)`, no `if`/`in`/weights. The log (EX9SDT Appendix, log 10871675, lines 227-238 and 270-283)
prints a blank line, `Table output written to: FILE`, a blank line and the table body, then a blank line. The
body has the counts of `tabulate` with one decimal and a thousands comma, `&`-separated, and `\\%` under every count
column. The file receives the same lines; no `tabular` wrapper is written because none is shown.
Anything else raises Unsupported: other options or styles, value labels, string variables, variables without a
variable label, a label with a LaTeX special character (whether the vendor escapes it is not shown), other file types.
"""
import numpy as np

from ..errors import StataError, Unsupported
from ..interp import command
from ..syntax import opt_lookup, parse_standard, split_top
from .core import path_of, write_output
from .tab import codes

SPECIAL = set("\\&%$#_{}~^")


def _label(var):
    text = var.label
    if not text:
        raise Unsupported("tabout: a variable without a variable label (heading not yet seen in a log)")
    if any(c in SPECIAL for c in text) or "\n" in text:
        raise Unsupported("tabout: a variable label with a LaTeX special character (escaping not yet seen in a log)")
    return text


def _cell(count):
    return f"{int(count):,}.0"


def _body_one(var, cats, counts, n):
    lines = [f"{_label(var)}&\\% \\\\", "\\hline"]
    lines += [f"{c}&{_cell(k)} \\\\" for c, k in zip(cats, counts)]
    lines.append(f"Total&{_cell(n)} \\\\")
    return lines


def _body_two(rvar, cvar, rcats, ccats, cnt):
    nc = len(ccats)
    lines = [f" & \\multicolumn{{{nc + 1}}}{{c}}{{{_label(cvar)}}} \\\\",
             f"{_label(rvar)}&{'&'.join(ccats)}&Total \\\\",
             "&" + "&".join(["\\%"] * (nc + 1)) + " \\\\",
             "\\hline"]
    for text, row in zip(rcats, cnt):
        lines.append(f"{text}&{'&'.join(_cell(k) for k in row)}&{_cell(row.sum())} \\\\")
    lines.append(f"Total&{'&'.join(_cell(k) for k in cnt.sum(axis=0))}&{_cell(cnt.sum())} \\\\")
    return lines


def _texts(var, cats):
    if var.vlabel:
        raise Unsupported("tabout: a variable with value labels (row text not yet seen in a log)")
    out = []
    for c in cats:
        if c != int(c):
            raise Unsupported("tabout: non-integer values (value text not yet seen in a log)")
        out.append(str(int(c)))
    return out


@command("tabout", 6)
def cmd_tabout(it, rest):
    p = parse_standard(rest)
    if p.weight or p.if_ or p.in_:
        raise Unsupported("tabout with weights, if or in (not yet seen in a log)")
    try:
        o = opt_lookup(p.options, "Replace Style() CLab()")
    except StataError as e:
        raise Unsupported(f"tabout option ({e.msg})")
    if "replace" not in o or o.get("style") != "tex" or o.get("clab") != "%":
        raise Unsupported("tabout: only `replace style(tex) clab(%)` is run (other options not yet seen in a log)")
    target = p.using
    head = split_top(rest, ",")[0].strip()
    if target and not (head.endswith(f'"{target}"') or head.endswith(f" {target}")):
        raise Unsupported("tabout: text after the file name (form not yet seen in a log)")
    if not target or not target.lower().endswith(".tex"):
        raise Unsupported("tabout: only a .tex file is written (other formats not yet seen in a log)")
    names = it.ds.expand_varlist(p.varlist.split())
    if len(names) not in (1, 2):
        raise Unsupported("tabout: one or two variables (other tables not yet seen in a log)")
    vars_ = [it.ds.find(n) for n in names]
    if any(v.isstr for v in vars_):
        raise Unsupported("tabout: a string variable (row text not yet seen in a log)")
    mask = np.ones(it.ds.N, dtype=bool)
    cats, idx = [], []
    for v in vars_:
        c, i = codes(v.data, mask, False)
        cats.append(c)
        idx.append(i)
    use = np.ones(it.ds.N, dtype=bool)
    for i in idx:
        use &= i >= 0
    if not use.any():
        raise StataError("no observations", 2000)
    kept = [sorted(set(i[use].tolist())) for i in idx]
    texts = [_texts(v, [c[k] for k in keep]) for v, c, keep in zip(vars_, cats, kept)]
    if len(vars_) == 1:
        counts = np.bincount([kept[0].index(k) for k in idx[0][use].tolist()], minlength=len(kept[0]))
        lines = _body_one(vars_[0], texts[0], counts, int(use.sum()))
    else:
        cnt = np.zeros((len(kept[0]), len(kept[1])), dtype=np.int64)
        pos = [{k: j for j, k in enumerate(keep)} for keep in kept]
        for a, b in zip(idx[0][use].tolist(), idx[1][use].tolist()):
            cnt[pos[0][a], pos[1][b]] += 1
        lines = _body_two(vars_[0], vars_[1], texts[0], texts[1], cnt)
    path = path_of(it, target)
    try:
        write_output(path, ("\n".join(lines) + "\n").encode("utf-8", "surrogateescape"), replace=True)
    except OSError:
        raise StataError(f"file {target} could not be opened", 603) from None
    it.print("")
    it.print(f"Table output written to: {target}")
    it.print("")
    for ln in lines:
        it.print(ln)
    it.print("")
