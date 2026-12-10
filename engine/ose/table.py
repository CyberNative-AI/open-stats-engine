"""The coefficient table estimators print, shared by every estimator.

Layout learned from published logs (HNPXO1, see docs/estimators/reghdfe.md; 3EDO2Y and 27102, see
docs/estimators/regress.md): rows grouped by factor-variable term, the numeric block 66 columns wide.

Name column (438 tables in three open-list logs): 12 wide when every row label fits in 12.
When a row label is longer, the column widens to the longest row label if the session is wide enough
(3EDO2Y at linesize 105: up to 32 with a 98-column table; 27102 at linesize 167), and stays 12 with
labels abbreviated `first10~last` when it is not (HNPXO1 at linesize 80: 15-character names). A
dependent variable longer than 13 never widens the column; it is abbreviated to it (a 25-character name
shows in 20). One of exactly 13 widens it to 13 when every row label is shorter (5T2U2K, linesize 99) and
also when longer row labels must be abbreviated, as long as the table stays inside the line (HWMZII at
linesize 80: a 79-column table, longer regressor names cut to 13; YVFD9A, narrower, keeps 12).
9N6PBH at linesize 90 adds two points: an 18-wide column (an 84-column table, 6 short of
the line) widens; value labels that would need 24 (a 90-column table) cap the column at linesize-67 = 23
and cut the label to `first20..`. So: widen while the table stays 6 or more
columns inside the line; variable names abbreviate in 12 when they would exceed the width (HNPXO1).
Value labels cut at printed width minus 67 when the table would reach the width (9N6PBH and 93GQFW).
A table exactly as wide as the line abbreviates in `areg` tables (NNRVNC: names of 13 characters, a 79-column table at
linesize 80), which pass `exact_fit_abbreviates`; every other caller still refuses that width until a log shows it.
A mix of long names and labels, or a gap below the widening margin, is refused.
Interaction rows with value labels print one line per factor, ending `label #|`, with the numbers on
the last factor's line (9N6PBH, two-factor interactions only).
A factorial interaction of an unlabelled factor and a continuous variable whose name exceeds a
12-column name field prints `factor#`, `c.`, and the abbreviated variable name on separate heading
lines (HNPXO1 Table 4, models 3 and 4).
A product of continuous variables (`c.a#c.b`) whose label is longer than the name field prints each operand
on its own line, right-aligned, with `#` in the gutter before `|` and the numbers on the last operand's line,
after a blank `|` row (29188 log 2547059 at linesize 80, lines 906-907 and 1275-1281; 93GQFW log 10192546
lines 2805-2807 in a 15-column field). Only when every operand fits the field: a longer operand is refused.
"""
import re

from .errors import Unsupported
from .commands.fmtconfirm import require_integer_format
from .fmt import gnum, lead, strip0

NUMW = 66                 # numeric block after the name column, "|" included
NAMEW = 12
WIDE_MARGIN = 6           # smallest witnessed gap between a widened table and the line width (84 in 90, 9N6PBH)


def _name(s, namew=NAMEW):
    if len(s) > namew:
        raise Unsupported(f"coefficient name {s} longer than {NAMEW} characters (abbreviation not pinned yet)")
    return s


def abbrev(s, w=NAMEW, *, names=None):
    """A name in a w-character column.

    names=None (callers outside coefficient tables): first w-2 characters, '~', last character. Pinned by HNPXO1
    logs (w=12, three names of 15 to 18 characters) and 3EDO2Y (w=20, a 25-character name). With names of ours:
    lnplantcapacity -> lnplantcap~y; at w=20, respondents_trust_council -> respondents_trust_~l.

    names = the variables in memory: the coefficient-table rule, `coef_abbrev` (docs/estimators/regress.md,
    "Long names in the name column"). Where no other variable shares a name's first w-2 characters and last
    character, both rules print the same label.
    """
    if len(s) <= w:
        return s
    if names is not None:
        return coef_abbrev(s, names, w)
    return s[:w - 2] + "~" + s[-1:]


# Two or more final digits and at most one letter after them. The maximal run is taken: `x12345` has a 5-digit tail.
NUMERIC_TAIL = re.compile(r"[0-9]{2,}[A-Za-z]?$")
# Numeric tails a coefficient table keeps whole, by length in characters (the digits and the letter, if any):
# 2 (NNRVNC areg, K9JONG reg), 3 (ILPFS3 reg, 26 rows), 4 (SIFZXK reg, NNRVNC areg and logit; with a letter, the
# J0ALHI dependent-variable header). Five or more characters (five or more digits, or four and a letter) have census
# rows but no open-list coefficient-table row: refused. Summarize keeps tails of up to four characters whole too.
KEPT_TAILS = (2, 3, 4)


def coef_abbrev(name, names, w=NAMEW):
    """`prefix~suffix` for a name longer than the w-wide name column of a coefficient table.

    1. A numeric tail (`NUMERIC_TAIL`) of 2 to 4 characters, digits and an optional final letter, is the shortest
       suffix tried; otherwise one character.
    2. From there, the fewest trailing characters whose pattern `prefix~suffix`, prefix = the first w-1-len(suffix)
       characters, matches no other variable in memory. Variables that are not in the table count, and so do
       variables short enough to print whole.
    Witnesses (open-list logs, scored against each package's own data): SIFZXK reg 92 of 92 rows, NNRVNC 28 of 28
    (reg, areg, logit). The one-character rule misses 51 and 10 of them, and fewest-characters
    without step 1 misses 34 and 8. In NNRVNC a 15-character dependent variable keeps five characters because a
    12-character variable outside the regression matches its 1- to 4-character patterns. ILPFS3 reg: a 3-digit
    tail kept whole in 26 rows, where fewest-characters keeps one. J0ALHI: a dependent-variable header keeps three
    digits and a letter; three characters or one would also name that variable alone.
    Refused, with no open-list coefficient-table row: a numeric tail of 5+ characters (5+ digits, or 4 and a
    letter); a suffix of 2+ characters in a column other than 12 wide; a variable that fits the pattern only with
    nothing (or less than nothing) between prefix and suffix; non-ASCII names.
    """
    if not name.isascii():
        raise Unsupported(f"coefficient table: abbreviation of non-ASCII name {name}")
    tail = NUMERIC_TAIL.search(name)
    floor = 1
    if tail:
        if len(tail[0]) not in KEPT_TAILS:
            raise Unsupported(f"coefficient table: name {name} ends in a numeric tail {tail[0]!r} whose abbreviation "
                              "no open-list coefficient table shows")
        floor = len(tail[0])
    pool = [other for other in names if other != name]
    for kept in range(floor, w - 1):
        if kept >= 2 and w != NAMEW:
            raise Unsupported(f"coefficient table: name {name} needs {kept} trailing characters in a {w}-wide column "
                              "(witnessed at 12 only)")
        prefix, suffix = name[:w - 1 - kept], name[-kept:]
        matches = [other for other in pool if other.startswith(prefix) and other.endswith(suffix)]
        if any(len(other) <= len(prefix) + len(suffix) for other in matches):
            raise Unsupported(f"coefficient table: abbreviation of {name}: a variable fits {prefix}~{suffix} with "
                              "nothing between, which no log shows")
        if not matches:
            return f"{prefix}~{suffix}"
    raise Unsupported(f"coefficient table: no abbreviation of {name} names one variable")


def memory_names(it):
    """Names of the variables in memory, for `abbrev(..., names=)`.

    Variables a command creates and we do not build (`ds.unbuilt`, psmatch2's `_id`, `_n1`, `_nn`, `_pdif`) are in
    the author's memory under known names, so they join the pool instead of refusing the table."""
    ds = getattr(it, "ds", None)
    if ds is None:
        return []
    return [v.name for v in ds.vars] + [name for name in ds.unbuilt if not ds.has(name)]


DEP_WIDEN_MAX = 13


def name_width(it, cols, extra=(), depvar=None, *, legacy=False, time_labels=True, margin=WIDE_MARGIN,
               exact_fit_abbreviates=False):
    """Width of the name column for these design columns (see the module docstring).

    A 13-character dependent variable widens the column when every row label is shorter (5T2U2K logit,
    width 13 in a 99-column session). Longer dependent variables never widen it (a 28-character one is
    abbreviated to the row width in 5T2U2K; 3EDO2Y).

    `margin` is the smallest gap between a widened table and the line that the caller's witness shows: 6 from
    9N6PBH (84 in 90); `xtreg, fe` passes 2 from H0TT9U (84 in 86, one fit of Table A1)."""
    need = [(len(x), False) for x in extra]
    if depvar is not None and len(depvar) <= DEP_WIDEN_MAX:
        need.append((len(depvar), False))
    for r in display_rows(it, cols, namew=32, check=False, legacy=legacy, time_labels=time_labels):
        if r[0] == "head":
            need.append((len(r[1]), False))
        elif r[0] == "row":
            need.append((len(r[1]) + (1 if r[3] else 0), bool(r[4])))
        elif r[0] == "irow":
            need.extend((len(lab) + 1, True) for lab in r[1])
    longest = max([n for n, _ in need] + [NAMEW])
    if longest <= NAMEW:
        return NAMEW
    width = it.width()
    if longest + NUMW + margin <= width and longest <= 32:
        return longest
    if longest + NUMW >= width:
        cap = width - 1 - NUMW
        over = [vl for n, vl in need if n > cap]
        if all(vl for vl in over) and NAMEW < cap <= 32:
            return cap                      # value labels cut with '..' (9N6PBH)
        if any(over):
            raise Unsupported("coefficient table with both long variable names and long value labels "
                              "(layout not pinned)")
        if longest + NUMW > width or (exact_fit_abbreviates and longest + NUMW == width):
            # Variable names abbreviated with '~' (HNPXO1) in 12, or in the width of a 13-character dependent
            # variable when that table still fits the line (HWMZII: 79 columns at linesize 80). `areg` tables also
            # abbreviate when the table is exactly as wide as the line (NNRVNC).
            dep = len(depvar) if depvar is not None and NAMEW < len(depvar) <= DEP_WIDEN_MAX else NAMEW
            return dep if dep + NUMW < width else NAMEW
    raise Unsupported(f"coefficient table {longest + NUMW} columns wide at linesize {width} "
                      "(widen-or-abbreviate rule not pinned this close to the line width)")


def cut_label(s, width):
    """A value label in `width` characters: first width-2, then '..' (9N6PBH: Federal state and lo..)."""
    return s if len(s) <= width else s[:width - 2] + ".."


def _level_label(it, var, lev, namew=NAMEW, *, base=False):
    """(text, uses value-label width rules) for one factor level."""
    tab = _vlabels(it, var)
    if tab is not None and lev in tab:
        if base:  # HNPXO1 Figure 4 uses the name abbreviation for a long base label.
            return abbrev(tab[lev], namew - 1), False
        return cut_label(tab[lev], namew - 1), True
    require_integer_format(it.ds.var(var), (lev,), "coefficient table factor level")
    s = str(int(lev))
    if len(s) > namew - 1:
        raise Unsupported(f"level {s} longer than {namew - 1} characters (abbreviation not pinned yet)")
    return s, False


def _vlabels(it, var):
    v = it.ds.var(var)
    if v.vlabel and v.vlabel in it.ds.value_labels:
        return it.ds.value_labels[v.vlabel]
    return None


def display_rows(it, cols, namew=NAMEW, check=True, *, legacy=False, time_labels=True):
    """List of ('blank',) | ('head', text[, separator]) |
    ('row', label, index, indent, is_value_label) | ('irow', [label per factor], index).

    check=False returns full (unabbreviated) labels, for measuring the name column."""
    if not check:
        namew = 10 ** 6
    nm = (lambda x: x) if not check else (lambda x: _name(x, namew))
    in_memory = memory_names(it) if check else []
    ab = (lambda x: x) if not check else (lambda x: abbrev(x, namew, names=in_memory))
    out = []
    i = 0
    n = len(cols)

    def blank():
        if out and out[-1][0] != "blank":
            out.append(("blank",))

    while i < n:
        t = cols[i].term
        j = i
        while j < n and cols[j].term is t:
            j += 1
        members = list(range(i, j))
        if not t.interaction and not t.comps[0].factor:
            comp = t.comps[0]
            if time_labels and comp.time is not None:
                operator, order = comp.time
                blank()
                out.append(("head", ab(comp.var)))
                out.append(("row", f"{operator}{order}.", i, legacy, False))
                blank()
            else:
                out.append(("row", ab(comp.var), i, False, False))
        elif not t.interaction:
            comp = t.comps[0]
            var = comp.var
            lag_factor = time_labels and comp.time is not None
            if len(members) == 1 and not lag_factor and not cols[i].base and _vlabels(it, var) is None:
                require_integer_format(it.ds.var(var), cols[i].levels, "coefficient table factor level")
                out.append(("row", nm(cols[i].name), i, False, False))
            else:
                blank()
                out.append(("head", nm(comp.name if lag_factor else var)))
                for k in members:
                    lab, vl = _level_label(it, var, cols[k].levels[0], namew, base=cols[k].base)
                    out.append(("row", lab, k, True, vl))
                if len(members) > 1 or lag_factor:
                    # A group of 2+ rows is closed by a separator (HNPXO1 a13 ownership with its base row,
                    # 3EDO2Y survey 2/3); a one-row group is not (HNPXO1 a02 ownership: State-owned then _cons).
                    blank()
        elif t.continuous_product:
            blank()
            name = cols[i].name
            operands = [f"c.{c.var}" for c in t.comps]
            if (check and len(name) > namew and "#".join(operands) == name
                    and all(len(op) <= namew for op in operands)):
                # 29188 (linesize 80, field 12) and 93GQFW (field 15): a product label longer than the field
                # prints one operand per line, right-aligned, `#` in the gutter, numbers on the last operand.
                # An operand longer than the field has no continuous-product witness and stays refused.
                for op in operands[:-1]:
                    out.append(("head", op, "#"))
                out.append(("row", operands[-1], i, False, False))
            else:
                out.append(("row", nm(name), i, False, False))
            blank()
        else:
            labelled = [c.factor and _vlabels(it, c.var) is not None for c in t.comps]
            if any(labelled) and not (len(t.comps) == 2 and all(labelled)):
                raise Unsupported("interaction rows with value labels other than two labelled factors "
                                  "(layout not pinned yet)")
            blank()
            if t.lone_slope and not legacy:
                factor, continuous = t.comps
                out.append(("head", nm(factor.var), "#"))
                out.append(("head", nm(f"c.{continuous.var}")))
            elif (namew == NAMEW and not legacy and len(t.comps) == 2
                  and t.comps[0].factor and not t.comps[1].factor and len(t.comps[1].var) > namew):
                factor, continuous = t.comps
                out.append(("head", nm(factor.var), "#"))
                out.append(("head", "c."))
                out.append(("head", ab(continuous.var)))
            else:
                head = "#".join(c.var if c.factor else f"c.{c.var}" for c in t.comps)
                out.append(("head", nm(head)))
            # Level labels of each factor are right-aligned to that factor's widest level (H0TT9U, `39  800` beside
            # `39 1000`), so a cell's label keeps its columns apart.
            parts = [[str(int(level)) for level, component in zip(cols[k].levels, t.comps) if component.factor]
                     for k in members] if not any(labelled) else []
            widths = [max(len(row[i]) for row in parts) for i in range(len(parts[0]))] if parts else []
            for k in members:
                if any(labelled):
                    out.append(("irow", [_level_label(it, c.var, lv, namew)[0]
                                         for c, lv in zip(t.comps, cols[k].levels)], k))
                    continue
                labs = []
                for component, level in zip(t.comps, cols[k].levels):
                    if component.factor:
                        require_integer_format(it.ds.var(component.var), (level,), "coefficient table factor level")
                        labs.append(str(int(level)).rjust(widths[len(labs)]))
                lab = " ".join(labs)
                if len(lab) > namew - 1:
                    raise Unsupported("interaction level label too long (layout not pinned yet)")
                out.append(("row", lab, k, True, False))
            blank()
        i = j
    return out


def _legacy_coef_number(x):
    """A coefficient-table cell: %9.0g, except 7 fixed decimals in [1e-5, 1e-4) and an unstripped %.2e below.

    First pinned on the older layout (R7RYIV); census of table rows in 3,332 logs (counts only, 11-27) shows it
    holds in every release: first column in [1e-5, 1e-4) 3,450 fixed / 0 e-notation, second column 9,935 / 3;
    below 1e-5 4,542 e-notation / 0 fixed; mantissas keep a trailing zero (422 `x.y0e`, 0 `x.ye`). EX9SDT log
    10871675 l.4552 (a margins table after mlogit, a cell in [1e-5, 1e-4)) is the newer-layout witness."""
    if 1e-5 <= abs(x) < 1e-4:
        return lead(strip0(f"{x:.7f}"))
    if 0 < abs(x) < 1e-5:
        return f"{x:.2e}"
    return gnum(x, 9)


def coef_line(label, indent, b, se, t, p, lo, hi, namew=NAMEW, *, legacy=False, number_format=None):
    lab = (label.rjust(namew - 1) + " ") if indent else label.rjust(namew)
    num = number_format or _legacy_coef_number
    return (f"{lab} |{num(b):>11}{num(se):>11}{t:9.2f}{p:8.3f}"
            f"{num(lo):>13}{num(hi):>12}")


def zero_line(label, indent, namew=NAMEW, status="omitted"):
    lab = (label.rjust(namew - 1) + " ") if indent else label.rjust(namew)
    return f"{lab} |{'0':>11}  ({status})"


def print_table(it, depvar, cols, stats, cons_stats, vce_title, level=95, stat="t", *,
                legacy=False, namew=None, number_format=None, time_labels=True, tail=None, rows=None,
                closing_rule=True):
    """stats[k] = (b, se, t, p, lo, hi) or None for base and omitted rows.

    stat="z" prints the maximum-likelihood variant: columns `z` and `P>|z|`, and the capital-S
    `Std. err.` title with no VCE row (5T2U2K logit, 22 tables; same widths as the t table).
    legacy=True prints the older `Coef.   Std. Err.` heading and small-number forms (R7RYIV).
    closing_rule=False leaves off the rule under the table; `areg` ends on its absorbed-variable line (NNRVNC).
    Long names abbreviate by `coef_abbrev` against the variables in memory."""
    w = namew or name_width(it, cols, depvar=depvar, legacy=legacy, time_labels=time_labels)
    rule = "-" * (w + NUMW)
    it.print(rule)
    if vce_title:
        vce_indent = 12 if legacy and stat == "z" else 15
        it.print(" " * (w + 1) + "|" + " " * vce_indent + vce_title)
        se_title = "std. err."
    else:
        se_title = "Std. err."       # no title row, capital S (5T2U2K plain regress; lincom in 9N6PBH)
    if legacy:
        heading = f"     Coef.   Std. Err.      {stat}    P>|{stat}|     [{level}% Conf. Interval]"
    else:
        tt = "      z    P>|z|" if stat == "z" else "      t    P>|t|"
        heading = f"Coefficient  {se_title}{tt}     [{level}% conf. interval]"
    it.print(f"{abbrev(depvar, w, names=memory_names(it)):>{w}} | {heading}")
    it.print("-" * (w + 1) + "+" + "-" * (NUMW - 2))
    if rows is None:
        rows = display_rows(it, cols, namew=w, legacy=legacy, time_labels=time_labels)
    if cons_stats is None and rows and rows[-1][0] == "blank":
        rows.pop()
    for r in rows:
        if r[0] == "blank":
            it.print(" " * (w + 1) + "|")
        elif r[0] == "head":
            sep = r[2] if len(r) == 3 else " "
            it.print(f"{r[1]:>{w}}{sep}|")
        elif r[0] == "irow":
            _, labs, k = r
            for lab in labs[:-1]:
                it.print(f"{lab:>{w - 1}} #|")
            if stats[k] is None:
                it.print(zero_line(labs[-1], True, w))
            else:
                it.print(coef_line(labs[-1], True, *stats[k], namew=w, legacy=legacy, number_format=number_format))
        else:
            _, label, k, indent, _vl = r
            if cols[k].base:
                it.print(zero_line(label, indent, w, status="base"))
            elif stats[k] is None:
                it.print(zero_line(label, indent, w, status=cols[k].status))
            else:
                it.print(coef_line(label, indent, *stats[k], namew=w, legacy=legacy, number_format=number_format))
    if cons_stats is not None:
        it.print(coef_line("_cons", False, *cons_stats, namew=w, legacy=legacy, number_format=number_format))
    if tail:
        # Lines under the coefficients, set off by a second rule (5T2U2K xtreg: sigma_u, sigma_e, rho).
        it.print("-" * (w + 1) + "+" + "-" * (NUMW - 2))
        for line in tail:
            it.print(line)
    if closing_rule:
        it.print(rule)


def panel_rows(it, cols):
    """Row labels for a multi-equation table, or None when a row needs a heading, a separator or an interaction line.

    The one witness (EX9SDT mlogit, 7 tables) has continuous variables and two-level factors only, each one line
    (`Age`, `1.Male`); a factor heading or blank line inside a panel is not in a log."""
    rows = display_rows(it, cols, namew=32)
    if any(r[0] != "row" or r[3] for r in rows):
        return None
    return rows


def print_panels(it, depvar, cols, rows, panels, vce_title, w):
    """A coefficient table with one panel per equation (EX9SDT mlogit, 7 tables).

    panels: [(label, stats, cons_stats)], stats[k] = (b, se, z, p, lo, hi) per design column, or (label, None, None)
    for the base outcome, printed `label |  (base outcome)`. Each panel opens with a rule and its label alone on a
    line, left-aligned in the name column; the rows follow as in print_table."""
    rule = "-" * (w + NUMW)
    sep = "-" * (w + 1) + "+" + "-" * (NUMW - 2)
    it.print(rule)
    if vce_title:
        it.print(" " * (w + 1) + "|" + " " * 15 + vce_title)
    se_title = "std. err." if vce_title else "Std. err."
    shown = abbrev(depvar, w, names=memory_names(it))
    it.print(f"{shown:>{w}} | Coefficient  {se_title}      z    P>|z|     [95% conf. interval]")
    for i, (label, stats, cons_stats) in enumerate(panels):
        it.print(sep)
        if stats is None:
            it.print(f"{label:<{w}} |  (base outcome)")
            continue
        it.print(f"{label:<{w}} |")
        for _, name, k, _, _ in rows:
            it.print(coef_line(name, False, *stats[k], namew=w))
        it.print(coef_line("_cons", False, *cons_stats, namew=w))
    it.print(rule)
