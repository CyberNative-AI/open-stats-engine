"""Replay formatted coefficient and matrix snapshots."""
import math
import re
from dataclasses import dataclass

from ..errors import StataError, Unsupported
from ..interp import command
from ..rtf import one_column_table, render_table
from ..syntax import opt_lookup, parse_options, split_top, unquote
from .core import path_of, write_output
from .esttab import _star
from .frmttable import MatrixTable, center_cell, column_widths

NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
TEXT = r'(?:"[^"\r\n]*"|[^"\s,\\]+)'
TARGET = re.compile(r'using\s+(' + TEXT + r')')
TITLES = re.compile(r'""\s*,\s*(' + TEXT + r')')
STORE = {"keep", "rtitle", "stats", "noautosumm", "store", "starlevels", "starloc"}
APPEND = {"replay", "append", "ctitles", "store", "note"}
EXPORT = {"replay", "replace"}
MATRIX_EXPORT = EXPORT | {"nocenter", "note", "plain", "ctitles", "multicol"}
OPTIONS = ("keep() rtitle() stats() noautosumm store() starlevels() starloc() "
           "replay() append() ctitles() note() replace nocenter plain multicol()")


@dataclass(frozen=True)
class Table:
    title: str
    rows: tuple[tuple[str, str], ...]
    note: str


def _name(options, key):
    name = options[key].strip()
    if not NAME.fullmatch(name):
        raise Unsupported(f"outreg {key}() requires one name")
    return name


def _cuts(arg):
    try:
        cuts = [float(s) / 100 for s in arg.split()]
    except ValueError:
        cuts = []
    if len(cuts) != 3 or not 0 < cuts[2] < cuts[1] < cuts[0] <= 1:
        raise Unsupported("outreg starlevels() requires three decreasing positive percentages")
    return cuts


def _coefficient_table(it, options):
    term = _name(options, "keep")
    label_arg = options["rtitle"].strip()
    if (options["stats"].strip() != "b" or options["starloc"].strip() != "1"
            or re.fullmatch(r'"[^"\r\n]*"', label_arg) is None):
        raise Unsupported('outreg requires stats(b), starloc(1) and rtitle("text")')
    label = unquote(label_arg)
    if label and not label.isprintable():
        raise Unsupported("outreg rtitle() requires printable text")
    cuts = _cuts(options["starlevels"])
    est = it.e
    if est.get("cmd") != "regress" or est.get("vce") != "robust" or "wtype" in est:
        raise Unsupported("outreg coefficient store requires an unweighted robust regression")
    terms = est["_colnames"]
    if term not in terms or term in est.get("_unpinned", {}):
        raise Unsupported(f"outreg keep(): coefficient {term} is unavailable")
    j = terms.index(term)
    b, variance, df = float(est["_b"][j]), float(est["V"][j, j]), est["df_r"]
    if not (math.isfinite(b) and math.isfinite(variance) and variance > 0 and math.isfinite(df) and df > 0):
        raise Unsupported("outreg requires a finite estimate with positive variance and residual degrees of freedom")
    levels = [(cut, "*" * n) for n, cut in enumerate(cuts, 1)]
    stars = _star(b, math.sqrt(variance), df, reversed(levels))
    note = "; ".join(f"{mark} p<{cut!r}" for cut, mark in levels)
    return Table(est["depvar"], ((label, f"{b:.3f}{stars}"),), note)


def _star_shift(field, number_width, stars):
    """Columns a starred cell moves left of an unstarred one.

    The unstarred number is centred in `field`; a starred cell is centred as
    number plus stars in the same field, so the number moves by the difference
    of the two floor-divided offsets. Two stars always give one column.
    """
    return (field - number_width) // 2 - (field - number_width - stars) // 2


def _display(it, table):
    label_width = max(len(label) for label, _ in table.rows)
    title_width = len(table.title)
    numbers = [(text.rstrip("*"), text[len(text.rstrip("*")):]) for _, text in table.rows]
    whole = max(number.index(".") for number, _ in numbers)
    value_width = max(whole + 4 + len(stars) for _, stars in numbers)
    field_width = max(title_width, value_width)
    if table.note:
        width = label_width + field_width + 6
        number_left = label_width + 4 + max(0, (field_width - whole - 4) // 2)
        centre_in = field_width
    else:
        # Leave room for a sign and for significance marks in the replay column.
        whole = max(whole, 2)
        value_width = whole + 4
        field_width = max(title_width, value_width + 5)
        width = label_width + field_width + 6
        number_left = label_width + 6 + max(0, (title_width - value_width - 4) // 2)
        # Inferred replay field: the title as typed (one trailing space, which the
        # parser strips) plus frmttable's 2 pad of width, i.e. parsed title + 3.
        centre_in = title_width + 3
    indent = " " * max(0, (it.linesize() - 1 - width) // 2)
    rule = indent + "-" * width
    it.print("")
    it.print(rule)
    it.print(indent + " " * (label_width + 4 + (field_width - title_width) // 2) + table.title)
    it.print(rule)
    for (label, _), (number, stars) in zip(table.rows, numbers):
        # Replay rows are centred as their own text (sign and digits count);
        # first-display rows share one block width.
        own = len(number) if not table.note else whole + 4
        left = number_left - _star_shift(centre_in, own, len(stars))
        it.print(indent + " " + label.ljust(left - 1) + number.rjust(whole + 4) + stars)
    it.print(rule)
    if table.note:
        it.print(table.note.center(max(len(table.note), it.linesize() - 1)).rstrip())
    it.print("")


def _append_table(it, tables, options):
    replay, append = _name(options, "replay"), _name(options, "append")
    match = TITLES.fullmatch(options["ctitles"].strip())
    if match is None or options["note"].strip() != '""':
        raise Unsupported('outreg append requires ctitles("", title) and note("")')
    title = unquote(match[1])
    if not title.strip() or not title.isprintable():
        raise Unsupported("outreg ctitles() requires a printable column title")
    if append not in tables:
        raise Unsupported(f"outreg append(): table {append} is unavailable")
    prefix = tables.get(replay)
    if isinstance(prefix, MatrixTable) or isinstance(tables[append], MatrixTable):
        raise Unsupported("outreg append() requires coefficient tables")
    if prefix is None:
        it.print_wrapped(f"warning: no table named {append} found with which to merge or append")
    rows = tables[append].rows
    if prefix is not None:
        rows = prefix.rows + rows
    return Table(title, rows, "")


def _matrix_headings(options, columns):
    first, second = split_top(options["ctitles"], "\\")
    headings = []
    for line in (first, second or ""):
        fields = line.strip()
        if not re.fullmatch(rf"{TEXT}(?:\s*,\s*{TEXT})*", fields):
            raise Unsupported("outreg matrix replay requires two printable ctitles() rows")
        titles = tuple(unquote(field) for field in re.findall(TEXT, fields))
        if any(title and not (title.isascii() and title.isprintable()) for title in titles):
            raise Unsupported("outreg matrix replay requires printable ASCII titles")
        headings.append(titles)
    top, bottom = headings
    # The first title row ends before the empty body column at the right.
    if (len(top) != columns + 1 or len(bottom) != columns + 2
            or top[0] or bottom[0] or not all(bottom[1:]) or any(top[2::2])):
        raise Unsupported("outreg matrix replay requires an empty stub and paired first-row headings")
    return top + ("",), bottom


def _matrix_pairs(value, columns):
    if columns % 2:
        raise Unsupported("outreg matrix replay pairs headings only over an even number of columns")
    pairs = tuple(range(1, columns + 1, 2))  # RTF column indices include the empty stub.
    spans = [re.fullmatch(r"\s*1\s*,\s*(\d+)\s*,\s*2\s*", span) for span in value.split(";")]
    if len(spans) != len(pairs) or any(match is None or match[1] != str(column + 1)
                                       for match, column in zip(spans, pairs)):
        raise Unsupported("outreg matrix replay requires adjacent pairs in the first heading row")
    return pairs


def _matrix_panels(rows, line_width):
    # Both panels repeat an empty two-character stub. The rule adds two more spaces' width.
    boxes = [width + 2 for width in column_widths(rows)]
    panels = []
    start, used = 1, 4
    for column, box in enumerate(boxes[1:], 1):
        if used + box > line_width:
            if column == start:
                raise Unsupported("outreg matrix replay has a column wider than the line")
            panels.append((start, column, used))
            start, used = column, 4
        used += box
    panels.append((start, len(boxes), used))
    if len(panels) != 2:
        raise Unsupported("outreg matrix replay requires the witnessed two-panel display")

    lines = []
    for start, end, width in panels:
        rule = " " * ((line_width - width) // 2) + "-" * width
        prefix = " " * ((line_width - width + 2) // 2 + 2)
        display = [prefix + "".join(center_cell(cell, box)
                                    for cell, box in zip(row[start:end], boxes[start:end]))
                   for row in rows]
        lines.extend(("", rule, *display[:2], rule, *display[2:], rule, "", ""))
    return lines


def _export_matrix(it, target, options, table):
    if not isinstance(table, MatrixTable) or options["note"].strip() != '""':
        raise Unsupported('outreg matrix replay requires a frmttable snapshot and note("")')
    columns = len(table.rows[0])
    headings = _matrix_headings(options, columns)
    pairs = _matrix_pairs(options["multicol"], columns)
    rows = (*headings, *(("", *row, "") for row in table.rows))
    lines = _matrix_panels(rows, it.linesize() - 1)
    data = render_table(rows, notes=("",), heading_rows=2, first_row_pairs=pairs)
    try:
        write_output(path_of(it, target), data, replace=False)
    except FileExistsError:
        raise Unsupported("outreg matrix replay cannot overwrite an existing file") from None
    it.print_wrapped("warning: matrix in ctitles option has varying size rows:")
    it.print_wrapped("    " + options["ctitles"].strip())
    for line in lines:
        it.print(line)


@command("outreg")
def cmd_outreg(it, rest):
    head, tail = split_top(rest)
    try:
        options = opt_lookup(parse_options(tail or ""), OPTIONS)
    except StataError as exc:
        raise Unsupported(f"outreg option ({exc.msg})") from None
    flags = {"noautosumm", "replace", "nocenter", "plain"}
    if any((key in flags) != (value is True) for key, value in options.items()):
        raise Unsupported("outreg option in an unsupported form")
    tables = getattr(it, "outreg_tables", {})
    if not head.strip() and options.keys() in (STORE, APPEND):
        name = _name(options, "store")
        if isinstance(tables.get(name), MatrixTable):
            raise Unsupported(f"outreg store(): table {name} is a matrix snapshot")
        table = _coefficient_table(it, options) if options.keys() == STORE else _append_table(it, tables, options)
        tables[name] = table
        it.outreg_tables = tables
    elif options.keys() in (EXPORT, MATRIX_EXPORT):
        target = TARGET.fullmatch(head.strip())
        if target is None or not unquote(target[1]).lower().endswith(".doc"):
            raise Unsupported("outreg export requires one .doc filename")
        replay = _name(options, "replay")
        if replay not in tables:
            raise Unsupported(f"outreg replay(): table {replay} is unavailable")
        table = tables[replay]
        filename = unquote(target[1])
        try:
            if options.keys() == MATRIX_EXPORT:
                _export_matrix(it, target[1], options, table)
                return
            if isinstance(table, MatrixTable):
                raise Unsupported("outreg matrix replay requires the matrix export options")
            write_output(path_of(it, target[1]), one_column_table(table.title, table.rows, table.note), replace=True)
        except OSError:
            raise StataError(f"file {filename} could not be opened", 603) from None
    else:
        raise Unsupported("outreg accepts only coefficient store, replay with append, or replay to .doc")
    _display(it, table)
