"""tabulate (one-way and two-way).

Layout rules below were read off authors' logs on the open list (one-way: five HNPXO1 tables, numeric and
labelled, one with `if`; two-way: 3EDO2Y plain, `row chi2` and `chi2`; 27102 `chi2`, `mi` and 3-column tables) and
are pinned by tests/unit/test_tab.py, on data of ours.
Anything those logs do not show raises Unsupported instead of being guessed. Not yet seen in any open-list log,
so refused: `freq` on a two-way table (one-way `freq` prints the default table), `cell` and `col` with `row` or on a
one-way table (two-way `col` alone and `col chi2` are in the EX9SDT Appendix log), two-way `sort`/`generate`, a
two-way table wider than 86 columns (panel split), column variables with value labels, a two-way row label of 4+ lines
or a spaced one that wraps to 2 (a spaced label in 3 lines is in the EX9SDT Appendix log), one-way string variables
stored wider than str10, with options or with empty strings (one logged table has a 39-column stub the rows shown do
not explain; EX9SDT shows a str5 one), non-integer values, stub wider than 32, a value-label table
with a text longer than every value shown, a cut label at any linesize but 90, tied frequencies under `sort`, headers over 3 lines, a long word after
other words in a label, matcell/matrow (no matrices yet), weights, tab1/tab2/tabi/tabm and every other option.
The variable label of `generate()` dummies (`year==1998`) is not pinned by any log yet; it is kept from the
documented behaviour and should be checked when a `describe` log shows it.
"""
import re
import unicodedata
from decimal import ROUND_HALF_UP, Decimal

import numpy as np

from .. import missing as M
from ..dataset import Variable
from ..errors import StataError, Unsupported
from ..fmt import gnum
from ..interp import command
from ..syntax import opt_lookup, parse_standard
from .combine import MERGE_LABELS
from .data import plural, row_mask
from .fmtconfirm import AUTOMATIC_INTEGER, require_default_format, require_integer_format

MIN_STUB = 11        # stub column is never narrower (HNPXO1 logs, short and 12-character names)
MAX_STUB = 32        # widest stub seen for a numeric variable is 15; wider is not in any log
CUT_STUB = 39        # 9N6PBH log 13891995 l.3684: a one-way labelled stub of 39 columns, the longest label cut to 39 (linesize 90)
CUT_WIDTH = 90       # printed width after the logged `set linesize 90`; a constant 39 and width-51 both fit that one table
MAX_HEADER_LINES = 3  # the longest wrapped header in the logs is 3 lines
FREQ_W, PCT_W = 11, 12


def dispw(s):
    """Display columns of s: East Asian wide and fullwidth characters take two."""
    return sum(2 if unicodedata.east_asian_width(c) in ("W", "F") else 1 for c in s)


def wrap_header(text, w):
    """Greedy word wrap at w columns; a word longer than w is cut into w-wide pieces.

    Seen in HNPXO1 logs: a multi-word variable label at 15 breaks at spaces; a single long word (a label
    with no spaces, or a 12-character name) at 11 is hard-cut.
    A long word after other words on the same label is not in any log.
    """
    words = text.split()
    if not words:
        return [""]
    if any(dispw(x) > w for x in words) and len(words) > 1:
        raise Unsupported("tabulate: a long unbroken word inside a longer variable label (layout not yet seen in a log)")
    lines, cur = [], ""
    for word in words:
        while dispw(word) > w:  # only reached when it is the sole word
            piece = ""
            for ch in word:
                if dispw(piece + ch) > w:
                    break
                piece += ch
            lines.append(piece)
            word = word[len(piece):]
        if not cur:
            cur = word
        elif dispw(cur) + 1 + dispw(word) <= w:
            cur += " " + word
        else:
            lines.append(cur)
            cur = word
    if cur:
        lines.append(cur)
    return lines


def pct2(x):
    """Two-decimal percent with exact ties rounded up: the logs round an exact tie up, so 1/32 prints as 3.13 where '%.2f' gives 3.12."""
    return str(Decimal(x).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def rjust(s, w):
    return " " * max(w - dispw(s), 0) + s


def value_text(x, var, tbl, nolabel):
    if x >= M.SYSMISS:
        return M.missing_label(x)
    if not nolabel and tbl is not None:
        k = int(x) if float(x).is_integer() else None
        if k is not None and k in tbl:
            return tbl[k]
    require_integer_format(var, (x,), "tabulate")
    return str(int(x))


def is_merge_outcome_table(tbl):
    """True when a value-label table holds exactly the outcome texts `merge` writes (codes 1-3, or 1-5 with update)."""
    keys = set(tbl)
    return keys in ({1, 2, 3}, set(MERGE_LABELS)) and all(tbl[k] == MERGE_LABELS[k] for k in keys)


def oneway(x, mask, var, ds, *, missing=False, nolabel=False, sort=False, width=None):
    """Return (values, counts, texts, stub_width) for a numeric variable on the selected rows."""
    d = x[mask]
    if not missing:
        d = d[d < M.SYSMISS]
    if d.size == 0:
        raise StataError("no observations", 2000)
    vals, counts = np.unique(d, return_counts=True)
    num = vals[vals < M.SYSMISS]
    if np.any(num != np.floor(num)):
        raise Unsupported("tabulate: non-integer values (value text layout not yet seen in a log)")
    tbl = ds.value_labels.get(var.vlabel) if var.vlabel else None
    texts = [value_text(v, var, tbl, nolabel) for v in vals]
    if sort:
        if len(set(counts.tolist())) != len(counts):
            raise Unsupported("tabulate, sort: tied frequencies (tie order not yet seen in a log)")
        order = np.argsort(-counts, kind="stable")
        vals, counts = vals[order], counts[order]
        texts = [texts[i] for i in order]
    w = max([MIN_STUB] + [dispw(t) for t in texts])
    full_w, cut = w, False
    if w > MAX_STUB and tbl and not nolabel and width == CUT_WIDTH and all(t.isascii() for t in texts):
        # Logged once (9N6PBH, linesize 90): stub 39, rows right-aligned, a longer label cut to its first 39
        # characters. Labels of 33-39 print whole in a stub of their own width. Whether the 39 is fixed or follows the
        # printed width (90 - 51) is not settled by one table, so other widths still refuse below.
        if any(len(t) > CUT_STUB and t[CUT_STUB - 1] == " " for t in texts):
            raise Unsupported("tabulate: a long value label cut at a space (layout not yet seen in a log)")
        texts, cut = [t[:CUT_STUB] for t in texts], True
        w = max([MIN_STUB] + [dispw(t) for t in texts])
    if tbl and not nolabel and is_merge_outcome_table(tbl):
        # The indicator `merge` writes: census, counts only, 55 one-way blocks in about 30 logs, both
        # label wordings, every set of codes shown ({1,2,3}, {1,3}, {2,3}, {3}), all print a 23-column stub, which is
        # the widest of the five outcome texts; none prints a stub sized from the codes shown.
        w = max([MIN_STUB] + [dispw(t) for t in MERGE_LABELS.values()])
    elif tbl and not nolabel:
        # Is the stub sized from the values shown or from every label defined? No log tells; refuse if they differ.
        wall = max([MIN_STUB] + [dispw(t) for t in tbl.values()])
        if wall != full_w:
            raise Unsupported("tabulate: value label table has a longer text than any value shown "
                              "(stub width rule not yet seen in a log)")
    if w > MAX_STUB and not cut:
        raise Unsupported("tabulate: stub column wider than 32 (layout not yet seen in a log)")
    return vals, counts, texts, w


MAX_STR_STORAGE = 10   # one-way string tables are built only for str1..str10 (see oneway_string)


def oneway_string(var, mask, options):
    """(values, counts, texts, stub_width) for a one-way table of a string variable, in the narrow witnessed form.

    EX9SDT Appendix log 10871675 l.2385: a str5 variable with two short values prints exactly like a numeric table,
    stub 11 + ` |`, rows in sort order. An older log has a 39-column stub that its rows (all short) do not explain,
    so the stub may follow the storage width; every reading agrees on the minimum stub when the storage width is 10
    or less, which is all that is built. Refused: wider storage, options, empty strings in the sample (missing for
    tabulate; not in a log), non-ASCII text (sort order not pinned), a non-default display format."""
    if options:
        raise Unsupported("tabulate of a string variable with options (layout not yet seen in a log)")
    if var.type == "strL" or int(var.type[3:]) > MAX_STR_STORAGE:
        raise Unsupported(f"tabulate of a {var.type} variable (stub width rule above str{MAX_STR_STORAGE} not "
                          "yet seen in a log)")
    require_default_format(var, "tabulate")
    d = var.data[mask]
    if d.size == 0:
        raise StataError("no observations", 2000)
    if any(x == "" for x in d):
        raise Unsupported("tabulate of a string variable holding empty strings (not yet seen in a log)")
    if not all(x.isascii() for x in d):
        raise Unsupported("tabulate of a string variable with non-ASCII text (sort order not pinned)")
    vals, counts = np.unique(np.asarray(d, dtype=str), return_counts=True)
    texts = [str(v) for v in vals]
    return vals, counts, texts, MIN_STUB


@command("tabulate", 2)
def cmd_tabulate(it, rest):
    p = parse_standard(rest, using=False)
    if p.weight:
        raise Unsupported("tabulate with weights")
    names = p.varlist.split()
    if not names:
        raise StataError("varlist required", 100)
    names = it.ds.expand_varlist(names)
    if len(names) > 2:
        raise StataError("too many variables specified", 103)
    try:
        o = opt_lookup(p.options, "Missing NOLabel Sort GENerate() ROW COLumn CELL CHI2 FREQ SUMmarize()")
    except StataError as e:
        raise Unsupported(f"tabulate option ({e.msg})")
    if "summarize" in o:
        arg = re.fullmatch(r"\s*[A-Za-z]+\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)\s*", p.opt_text)
        if len(names) != 1 or p.exp is not None or p.if_ == "" or p.in_ == "" or arg is None:
            raise Unsupported("tabulate summarize() requires one group variable and a single summarize(varname) option")
        return oneway_summary(it, p, names[0], arg[1])
    if "nosummarize" in o:
        raise Unsupported("tabulate option (nosummarize not allowed)")
    if "column" in o and (len(names) != 2 or "row" in o):
        raise Unsupported("tabulate: `col` only on a two-way table without `row` (layout not yet seen in a log)")
    for k in ("cell", "nofreq") + (("col", "column") if len(names) != 2 else ()):
        if k in o:
            raise Unsupported(f"tabulate, {k} (layout not yet seen in an open-list log)")
    if len(names) == 2:
        if "freq" in o:
            # Only the one-way form is witnessed (EX9SDT Appendix: 22 of 22 one-way echoes print the default table).
            raise Unsupported("tabulate varname1 varname2, freq (layout not yet seen in a log)")
        return twoway_cmd(it, p, o, names)
    if "row" in o or "chi2" in o:
        raise Unsupported("tabulate varname, row/chi2 (not allowed with one variable)")
    var = it.ds.find(names[0])
    mask = row_mask(it, p)
    miss, nolab, srt = "missing" in o, "nolabel" in o, "sort" in o
    stub = o.get("generate")
    if "generate" in o and (stub is True or not str(stub).strip()):
        raise StataError("option generate() requires a stub", 198)
    if var.isstr:
        vals, counts, texts, w = oneway_string(var, mask, o)
    else:
        vals, counts, texts, w = oneway(var.data, mask, var, it.ds, missing=miss, nolabel=nolab, sort=srt, width=it.width())
    n = int(counts.sum())
    if stub:
        stub = stub.strip()
        for k in range(1, len(vals) + 1):
            if it.ds.has(f"{stub}{k}"):
                raise StataError(f"variable {stub}{k} already defined", 110)
    # --- print ---
    head = wrap_header(var.label or var.name, w)
    if len(head) > MAX_HEADER_LINES:
        raise Unsupported("tabulate: variable label wraps to more than 3 lines (layout not yet seen in a log)")
    it.print("")
    for ln in head[:-1]:
        it.print(f"{rjust(ln, w)} |")
    it.print(f"{rjust(head[-1], w)} |{'Freq.':>{FREQ_W}}{'Percent':>{PCT_W}}{'Cum.':>{PCT_W}}")
    rule = "-" * (w + 1) + "+" + "-" * (FREQ_W + 2 * PCT_W)
    it.print(rule)
    cum = 0
    for t, c in zip(texts, counts):
        cum += int(c)
        it.print(f"{rjust(t, w)} |{int(c):>{FREQ_W},}{pct2(100.0 * int(c) / n):>{PCT_W}}{pct2(100.0 * cum / n):>{PCT_W}}")
    it.print(rule)
    it.print(f"{rjust('Total', w)} |{n:>{FREQ_W},}{100.0:>{PCT_W}.2f}")
    it.r = {"N": float(n), "r": float(len(vals))}
    if stub:
        allv = var.data
        take = mask & ((allv < M.SYSMISS) | miss)
        order = np.argsort(vals)  # dummies follow value order, not display order
        for k, i in enumerate(order, start=1):
            col = np.where(take, (allv == vals[i]).astype(np.float64), M.SYSMISS)
            lab = f"{var.name}=={texts[i]}"
            it.ds.add(Variable(f"{stub}{k}", "byte", col, label=lab))


def oneway_summary(it, p, group_name, summary_name):
    """Default unweighted summary table for a numeric group and a numeric response."""
    ds = it.ds
    group, response = ds.find(group_name), ds.find(summary_name)
    if group.isstr or response.isstr:
        raise Unsupported("tabulate summarize() requires numeric group and summary variables")
    if not AUTOMATIC_INTEGER.fullmatch(response.format):
        raise Unsupported(f"tabulate summarize() with summary display format {response.format}")

    mask = row_mask(it, p) & (response.data < M.SYSMISS)
    values, indices = codes(group.data, mask, missing=False)
    if not values:
        raise StataError("no observations", 2000)
    used = indices >= 0
    y = response.data[used]
    groups = indices[used]
    counts = np.bincount(groups)
    subsets = np.split(y[np.argsort(groups, kind="stable")], np.cumsum(counts[:-1]))

    labels = ds.value_labels.get(group.vlabel) if group.vlabel else None
    texts = [value_text(value, group, labels, False) for value in values]
    group_title = group.label or group.name
    summary_title = response.label or response.name
    if not all(text.isascii() and text.isprintable() for text in [group_title, summary_title, *texts]):
        raise Unsupported("tabulate summarize() with non-ASCII or nonprinting labels")
    # A one-way summary has a fixed stub; the printed labels use its first nine display characters.
    texts = [text[:9] if labels is not None and value in labels else text for value, text in zip(values, texts)]
    column_width = 12
    stats_width = 3 * column_width
    head = wrap_header(group_title, MIN_STUB)
    title = wrap_header("Summary of " + summary_title, stats_width - 1)
    if len(head) > MAX_HEADER_LINES or len(title) > 2 or any(len(text) > MIN_STUB for text in texts):
        raise Unsupported("tabulate summarize() with labels outside the witnessed table layout")

    def row(text, numbers):
        with np.errstate(over="ignore", invalid="ignore"):
            mean = float(numbers.mean())
            sd = float(numbers.std(ddof=1)) if numbers.size > 1 else 0.0
        if not np.isfinite([mean, sd]).all() or sd >= M.SYSMISS:
            raise Unsupported("tabulate summarize() statistics outside the numeric range")
        return (f"{text:>{MIN_STUB}} |{gnum(mean, 10):>{column_width}}"
                f"{gnum(sd, 10):>{column_width}}{numbers.size:>{column_width},}")

    rows = [row(text, subset) for text, subset in zip(texts, subsets)]
    total = row("Total", y)
    rule = "-" * (MIN_STUB + 1) + "+" + "-" * stats_width
    header_rows = max(len(head), len(title) + 1)
    head = [""] * (header_rows - len(head)) + head
    title = [""] * (header_rows - len(title) - 1) + title
    it.print("")
    for left, right in zip(head[:-1], title):
        spacing = " " * ((stats_width - len(right)) // 2 + 1) if right else ""
        it.print(f"{left:>{MIN_STUB}} |{spacing}{right}")
    it.print(f"{head[-1]:>{MIN_STUB}} |{'Mean':>{column_width}}{'Std. dev.':>{column_width}}{'Freq.':>{column_width}}")
    it.print(rule)
    for line in rows:
        it.print(line)
    it.print(rule)
    it.print(total)
    # No log reads r() after a summary table; refuse a read rather than leave r() empty.
    it.r = {"_unavailable": "tabulate summarize() stored results"}


MAX_LABEL2 = 21       # widest two-way row value label printed in full in a log
MIN_STUB2 = 10        # two-way stub never narrower (the logs pad a short row-variable name to 10)
CELL_W = 10           # every count/percent cell, and the Total column, is 10 wide
MAX_WIDTH2 = 86       # widest two-way table in the logs; panel splitting is in no log


def key_box(kind):
    """The key box above a two-way table: `row percentage` (HNPXO1 and 3EDO2Y logs) or `column percentage`
    (EX9SDT Appendix log 10871675, lines 240-247). Texts are centred with the odd space on the right."""
    inner = max(len(kind), len("frequency")) + 2
    rule = "+" + "-" * inner + "+"

    def centred(t):
        left = (inner - len(t)) // 2
        return "|" + " " * left + t + " " * (inner - len(t) - left) + "|"
    return (rule, "| Key" + " " * (inner - 4) + "|", "|" + "-" * inner + "|", centred("frequency"), centred(kind), rule)


KEY_ROW = key_box("row percentage")
KEY_COL = key_box("column percentage")


def codes(x, mask, missing):
    """Categories of x on the selected rows: (display values sorted, per-row category index or -1)."""
    if x.dtype == object:
        keep = mask & ((x != "") | missing)
        cats = sorted(set(x[keep].tolist()))
        return cats, np.array([cats.index(v) if k else -1 for v, k in zip(x.tolist(), keep.tolist())])
    keep = mask & ((x < M.SYSMISS) | missing)
    cats = np.unique(x[keep])
    if np.any((cats < M.SYSMISS) & (cats != np.floor(cats))):
        raise Unsupported("tabulate: non-integer values (value text layout not yet seen in a log)")
    idx = np.full(x.shape, -1)
    idx[keep] = np.searchsorted(cats, x[keep])
    return cats.tolist(), idx


def twoway_cmd(it, p, o, names):
    for k in ("sort", "generate"):
        if k in o:
            raise Unsupported(f"tabulate varname1 varname2, {k} (layout not yet seen in a log)")
    rv, cv = it.ds.find(names[0]), it.ds.find(names[1])
    mask = row_mask(it, p)
    miss, nolab, row, chi2 = "missing" in o, "nolabel" in o, "row" in o, "chi2" in o
    col = "column" in o
    rcats, ri = codes(rv.data, mask, miss)
    ccats, ci = codes(cv.data, mask, miss)
    use = (ri >= 0) & (ci >= 0)
    n = int(use.sum())
    if n == 0:
        raise StataError("no observations", 2000)
    # Categories with no observation in the table disappear (Stata drops them), so recount from the used rows.
    rkeep, ckeep = sorted(set(ri[use].tolist())), sorted(set(ci[use].tolist()))
    rmap, cmap = {k: i for i, k in enumerate(rkeep)}, {k: i for i, k in enumerate(ckeep)}
    cnt = np.zeros((len(rkeep), len(ckeep)), dtype=np.int64)
    for a, b in zip(ri[use].tolist(), ci[use].tolist()):
        cnt[rmap[a], cmap[b]] += 1
    nr, nc = cnt.shape
    # --- text of categories ---
    def texts(var, cats, keep, is_col):
        if var.isstr:
            require_default_format(var, "tabulate")
            t = [cats[k] for k in keep]
            if any(dispw(x) > MIN_STUB2 for x in t):
                raise Unsupported("tabulate of a string variable wider than 10 (stub width rule not yet seen in a log)")
            return t
        tbl = it.ds.value_labels.get(var.vlabel) if var.vlabel else None
        if is_col and tbl and not nolab:
            raise Unsupported("tabulate: column variable with value labels (header layout not yet seen in a log)")
        t = [value_text(cats[k], var, tbl, nolab) for k in keep]
        if is_col and any(dispw(x) > CELL_W for x in t):
            raise Unsupported("tabulate: column value wider than 10 (layout not yet seen in a log)")
        if not is_col and tbl and not nolab and any(dispw(x) > MAX_LABEL2 for x in t):
            # QSUKIB study 2 log (7241004): a 24-character label prints cut to 21 in a 21-wide stub, and a
            # 21-character one in full. One cut is not a rule, so a longer row label refuses.
            raise Unsupported("tabulate: two-way row value label longer than 21 (the one logged case cuts it)")
        if not is_col and tbl and not nolab:
            wall = max([MIN_STUB2] + [dispw(x) for x in tbl.values()])
            if wall != max([MIN_STUB2] + [dispw(x) for x in t]):
                raise Unsupported("tabulate: value label table has a longer text than any value shown "
                                  "(stub width rule not yet seen in a log)")
        return t
    rt, ct = texts(rv, rcats, rkeep, False), texts(cv, ccats, ckeep, True)
    w = max([MIN_STUB2, dispw("Total")] + [dispw(x) for x in rt])
    if w > MAX_STUB:
        raise Unsupported("tabulate: stub column wider than 32 (layout not yet seen in a log)")
    bw = CELL_W + (CELL_W + 1) * (nc - 1)  # width of the column block
    if w + 2 + bw + 2 + CELL_W > MAX_WIDTH2:
        raise Unsupported("tabulate: table wider than any in a log (panel split not yet seen)")
    # Counts of 1,000 or more carry a thousands comma in the same 10-wide cell (QSUKIB study 1 and 2 logs, file
    # ids 7240999 and 7241004, Total row). A count too wide for the cell is unseen.
    if n >= 10 ** 9:
        raise Unsupported("tabulate: a two-way count too wide for its cell (layout not yet seen in a log)")
    if chi2 and (nr < 2 or nc < 2):
        raise Unsupported("tabulate, chi2: table with a single row or column (output not yet seen in a log)")
    rlab, clab = rv.label or rv.name, cv.label or cv.name
    pieces = wrap_header(rlab, w)
    # Wrapped row labels: a hard-cut single word in 2 pieces (3EDO2Y) or a spaced label in 3 (EX9SDT Appendix,
    # log 10871675, lines 243-245); a spaced label in 2 pieces or a longer wrap is in no log.
    if len(pieces) > 3 or len(pieces) == 3 and " " not in rlab or (len(pieces) == 2 and " " in rlab):
        raise Unsupported("tabulate: row variable label that wraps (layout not yet seen in a log beyond a cut name)")
    cpieces = [clab]
    if dispw(clab) > bw:
        # EX9SDT Appendix (log 10871675): a spaced label wider than the block wraps greedily into two lines,
        # each centred over the block at (bw - len) // 2 + 1. Lines 1271-1273 put them over a row name hard-cut
        # in two; lines 1510-1512 over a one-line row name, with the stub blank on both label lines. Census:
        # all 36 two-line labels over a one-line row name (12 logs, blocks of 1 to 5 columns) centre that way.
        # One long word is cut hard at the block width and its rest centred the same way (EX9SDT l.2446-2449, over a
        # row name cut in two). Census, counts only: 12 such headers in 8 logs (7 over a two-piece row name, 5 over a
        # blank stub), all centred at (bw - len) // 2 + 1. Three lines or a three-piece row name are in no open log.
        cpieces = wrap_header(clab, bw)
        if len(cpieces) != 2 or len(pieces) > 2:
            raise Unsupported("tabulate: column variable label wider than the column block (layout not yet seen "
                              "in a log beyond a two-line label over a one- or two-piece row name)")
    # --- print ---
    it.print("")
    if row or col:
        for ln in (KEY_ROW if row else KEY_COL):
            it.print(ln)
        it.print("")
    # The column variable's label sits on the line above the one holding the last piece of the row label.
    heads = pieces if len(pieces) > 1 else ["", pieces[0]]
    if len(cpieces) == 2:
        heads = [""] + heads
    for ln in heads[:-1 - len(cpieces)]:
        it.print(f"{rjust(ln, w)} |")
    for ln, cl in zip(heads[-1 - len(cpieces):-1], cpieces):
        it.print(f"{rjust(ln, w)} |{' ' * ((bw - dispw(cl)) // 2 + 1)}{cl}")
    second = heads[-1]

    def cells(vals):
        return "".join(f"{rjust(v, CELL_W)}" if i == 0 else f" {rjust(v, CELL_W)}" for i, v in enumerate(vals))
    it.print(f"{rjust(second, w)} |{cells(ct)} |{rjust('Total', CELL_W)}")
    rule = "-" * (w + 1) + "+" + "-" * (bw + 1) + "+" + "-" * CELL_W
    it.print(rule)
    rtot, ctot = cnt.sum(axis=1), cnt.sum(axis=0)

    def line(label, counts, tot, pct_den, col_den=None):
        it.print(f"{rjust(label, w)} |{cells([f'{int(c):,}' for c in counts])} |{rjust(f'{int(tot):,}', CELL_W)} ")
        if row:
            pc = [pct2(100.0 * int(c) / pct_den) for c in counts]
            it.print(f"{' ' * w} |{cells(pc)} |{rjust('100.00', CELL_W)} ")
        elif col:
            pc = [pct2(100.0 * int(c) / int(d)) for c, d in zip(counts, col_den)]
            it.print(f"{' ' * w} |{cells(pc)} |{rjust(pct2(100.0 * int(tot) / n), CELL_W)} ")
    for i in range(nr):
        line(rt[i], cnt[i], rtot[i], int(rtot[i]), ctot)
        if row or col or i == nr - 1:
            it.print(rule)
    line("Total", ctot, n, n, ctot)
    it.print("")
    it.r = {"N": float(n), "r": float(nr), "c": float(nc)}
    if chi2:
        exp = np.outer(rtot, ctot) / n
        stat = float(((cnt - exp) ** 2 / exp).sum())
        df = (nr - 1) * (nc - 1)
        if df > 99:
            raise Unsupported("tabulate, chi2: more than 99 degrees of freedom (line layout not yet seen in a log)")
        from scipy import stats as SS
        pv = float(SS.chi2.sf(stat, df))
        # the line is right-aligned on its '=' sign: 10 spaces before a 1-digit df, 9 before a 2-digit df
        it.print(f"{' ' * (11 - len(str(df)))}Pearson chi2({df}) = {stat:8.4f}   Pr = {pv:5.3f}")
        it.r.update({"chi2": stat, "p": pv})


for _name in ("tab1", "tab2", "tabm"):
    def _unsup(it, rest, _n=_name):
        raise Unsupported(f"{_n}")
    command(_name, len(_name))(_unsup)
