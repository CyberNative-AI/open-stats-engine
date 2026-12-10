"""test (Wald test of coefficients) after regress (F) and logit (chi2).

Every number printed here is recorded in docs/estimators/predict-test.md with its formula, source and the
independent check. Layout from open-list logs: UYWSDC (`test` of several names after `reg ..., robust`: the numbered
constraint list, then the `F(` line and `Prob > F` line) and G1UYL0 (the `chi2(` / `Prob > chi2` pair); census logs give
`a - b = 0` for `test a = b`, with the terms in model column order (`- b + a = 0` when b comes first), `1.x = 0` for a
factor level, and ` (10)` for the tenth constraint.

Built: `test v1 [v2 ...]` (each coefficient zero, jointly), `test v1 = 0`, `test v1 = v2` and one restriction whose
sides are sums and differences of names (`test a + ab = c + cb`, net multipliers 1 or -1), naming coefficients
exactly as the model shows them (a variable name, a factor level such as `2.year`, `_cons`). Everything else
(accumulate, equations, coefficients times constants, chained or nonzero constraints, `_b[]`, a constraint that
drops as collinear, a weighted fit) raises Unsupported until a log shows its layout.
"""
import re

import numpy as np
from scipy import stats as SS

from ..errors import StataError, Unsupported
from ..fmt import constraint_lines
from ..interp import command, require_identified_coefficients

TOKEN = re.compile(r"^[A-Za-z0-9_.#]+$")
MAX_CONSTRAINTS = 99          # ` (99)`: two digits in the numbering, as the logs print ` (10)` and ` (36)`
SINGULAR = 1e12               # condition number of R V R' above which a constraint is treated as dropped


def print_constraint(it, number, text):
    """One constraint line, wrapped as the logs wrap it (fmt.constraint_lines); refuse a word wider than the line."""
    lines = constraint_lines(number, text, it.width())
    if lines is None:
        raise Unsupported("constraint with a name wider than the line (no log shows its wrap)")
    for line in lines:
        it.print(line)


def _coefficient(it, e, token):
    """Index of the coefficient a token names: its exact model name only."""
    require_identified_coefficients(e, (token,))
    names = e["_colnames"]
    if token in names:
        return names.index(token)
    # An abbreviated or absent name: no log shows how test resolves it or what it prints, so it refuses.
    raise Unsupported(f"test {token}: not a coefficient name exactly as the model prints it "
                      "(abbreviations and absent names are not pinned by a log)")


def _constraints(it, e, text):
    """[(row of R, constraint text)] for a varlist, `v = 0` or `v1 = v2`."""
    k = len(e["_colnames"])
    if "=" not in text:
        tokens = text.split()
        if not tokens or not all(TOKEN.match(t) for t in tokens):
            raise Unsupported(f"test {text} (only coefficient names are built)")
        idx = [_coefficient(it, e, t) for t in tokens]
        if len(set(idx)) != len(idx):
            raise Unsupported("test naming a coefficient twice")
        out = []
        for j in idx:
            row = np.zeros(k)
            row[j] = 1.0
            out.append((row, f"{e['_colnames'][j]} = 0"))
        return out
    sides = [s.strip() for s in text.split("=")]
    if len(sides) == 2 and "==" not in text and all(sides) and not all(TOKEN.match(s) for s in sides):
        return [_linear_constraint(it, e, text, *sides)]
    if len(sides) != 2 or "==" in text or not all(TOKEN.match(s) for s in sides):
        raise Unsupported(f"test {text} (only `v = 0`, `v1 = v2` and sums of names on each side are built)")
    left, right = sides
    row = np.zeros(k)
    j = _coefficient(it, e, left)
    if re.fullmatch(r"[-+]?[0-9.]+", right):
        if float(right) != 0.0 or right.lstrip("+-") != "0":
            raise Unsupported("test against a constant other than 0 (layout not seen in a log)")
        row[j] = 1.0
        return [(row, f"{e['_colnames'][j]} = 0")]
    m = _coefficient(it, e, right)
    if m == j:
        raise Unsupported("test of a coefficient equal to itself")
    row[j], row[m] = 1.0, -1.0
    return [(row, f"{_shown(e, row)} = 0")]


def _shown(e, row):
    """Terms in model column order, a leading minus on the first term when its coefficient is -1."""
    text_out = ""
    for pos, c in enumerate(np.flatnonzero(row)):
        name = e["_colnames"][c]
        if pos == 0:
            text_out = name if row[c] > 0 else f"- {name}"
        else:
            text_out += f" + {name}" if row[c] > 0 else f" - {name}"
    return text_out


SUM = re.compile(r"^[-+]?\s*[A-Za-z0-9_.#]+(?:\s*[-+]\s*[A-Za-z0-9_.#]+)*$")


def _linear_constraint(it, e, text, left, right):
    """One restriction `sum = sum` or `sum = 0`, each side names joined by + and - (YVFD9A Covidrisk_appendix:
    `test a + ab = c + cb` after reg, robust prints `( 1)` with lhs - rhs in model column order, then the F pair).

    Each name must be a coefficient exactly as the model shows it, named once, so every multiplier is 1 or -1.
    A name given twice, multipliers, constants other than 0 and parentheses have no log witness, so they refuse."""
    k = len(e["_colnames"])
    row = np.zeros(k)
    named = set()
    for side, sign in ((left, 1.0), (right, -1.0)):
        if sign < 0 and re.fullmatch(r"[-+]?\s*0", side):
            continue
        if not SUM.match(side) or re.search(r"(^|[-+]\s*)[-+]?[0-9.]+(\s|$)", side):
            raise Unsupported(f"test {text} (only sums and differences of coefficient names, or 0, on each side)")
        for op, token in re.findall(r"([-+]?)\s*([A-Za-z0-9_.#]+)", side):
            j = _coefficient(it, e, token)
            if j in named:
                raise Unsupported("test naming a coefficient twice (how Stata folds it is not pinned by a log)")
            named.add(j)
            row[j] += -sign if op == "-" else sign
    if not np.any(row):
        raise Unsupported(f"test {text} (no term left)")
    return (row, f"{_shown(e, row)} = 0")


@command("test", 4)
def cmd_test(it, rest):
    e = it.e
    if not e:
        raise StataError("last estimates not found", 301)
    if e.get("cmd") not in ("regress", "logit", "xtpcse") or "_b" not in e:
        raise Unsupported(f"test after {e.get('cmd')} (only after regress and logit or an xtpcse fit)")
    if e.get("wtype"):
        raise Unsupported(f"test after a weighted fit ({e['wtype']})")
    if "," in rest or "(" in rest or "[" in rest or ":" in rest:
        raise Unsupported("test with options, parentheses, equations or _b[] terms (layout not seen in a log)")
    text = rest.strip()
    if not text:
        raise Unsupported("test without arguments (message not pinned)")
    rows = _constraints(it, e, text)
    q = len(rows)
    if q > MAX_CONSTRAINTS:
        raise Unsupported("test with 100 or more constraints (numbering layout not seen in a log)")
    R = np.array([r for r, _ in rows])
    for j in np.flatnonzero(np.abs(R).sum(axis=0)):
        col = e["_cols"][j] if j < len(e["_cols"]) else None
        if col is not None and getattr(col, "omitted", False):
            raise Unsupported("test of an omitted coefficient (the dropped-constraint note is not pinned by a log)")
    b = np.asarray(e["_b"], dtype=np.float64)
    V = np.asarray(e["V"], dtype=np.float64)
    Rb = R @ b
    RVR = R @ V @ R.T
    if not np.all(np.isfinite(RVR)) or np.linalg.cond(RVR) > SINGULAR:
        raise Unsupported("test whose constraints are collinear or whose variance is singular "
                          "(Stata drops a constraint; the note is not pinned by a log)")
    wald = float(Rb @ np.linalg.solve(RVR, Rb))
    if e["cmd"] == "regress":
        df_r = int(e["df_r"])
        if not 0 < df_r < 1_000_000:
            raise Unsupported("test with residual degrees of freedom outside the layout seen in a log")
        F = wald / q
        stat, p = F, float(SS.f.sf(F, q, df_r))
    else:
        stat, p = wald, float(SS.chi2.sf(wald, q))
    # Census logs print at most four integer digits (2,639 F lines); five fill %8.2f, six would overflow it.
    if not np.isfinite(stat) or stat >= 99999.995:
        raise Unsupported("test statistic of 100000 or more (format not seen in a log)")
    it.print("")
    for i, (_, constraint) in enumerate(rows, 1):
        print_constraint(it, i, constraint)
    it.print("")
    if e["cmd"] == "regress":
        it.print(f"       F({q:3d},{df_r:6d}) ={F:8.2f}")
        it.print(f"            Prob > F ={p:10.4f}")
        it.r = {"F": F, "p": p, "df": float(q), "df_r": float(df_r), "drop": 0.0}
    else:
        it.print(f"           chi2({q:3d}) ={wald:8.2f}")
        it.print(f"         Prob > chi2 ={p:10.4f}")
        it.r = {"chi2": wald, "p": p, "df": float(q), "drop": 0.0}
