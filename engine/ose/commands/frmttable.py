"""Display and store the witnessed full-width matrix table."""

from dataclasses import dataclass

import numpy as np

from ..errors import StataError, Unsupported
from ..interp import command
from ..missing import SYSMISS
from ..syntax import opt_lookup, parse_options, split_top
from .matrix import NAME, stored


@dataclass(frozen=True)
class MatrixTable:
    rows: tuple[tuple[str, ...], ...]


def column_widths(rows):
    return [max(map(len, column)) for column in zip(*rows)]


def center_cell(text, width):
    left = (width - len(text)) // 2
    return (" " * left + text).ljust(width)


@command("frmttable")
def cmd_frmttable(it, rest):
    head, tail = split_top(rest)
    try:
        options = opt_lookup(parse_options(tail or ""), "statmat() store() sfmt()")
    except StataError as exc:
        raise Unsupported(f"frmttable option ({exc.msg})") from None
    if head.strip() or options.keys() != {"statmat", "store", "sfmt"} or True in options.values():
        raise Unsupported("frmttable accepts only statmat(), store() and sfmt()")
    matrix_name = options["statmat"].strip()
    table_name = options["store"].strip()
    if not (NAME.fullmatch(matrix_name) and NAME.fullmatch(table_name)):
        raise Unsupported("frmttable statmat() and store() each require one name")
    matrix = stored(it, matrix_name)
    if any(names is not None for names in (matrix.rn, matrix.cn, matrix.re)):
        raise Unsupported("frmttable statmat() with recorded row or column names")
    values = matrix.a
    formats = [value.strip() for value in options["sfmt"].split(",")]
    if formats != ["f"] * values.shape[1]:
        raise Unsupported("frmttable sfmt() requires one f per matrix column")
    if not values.size or not np.all(np.isfinite(values) & (values >= 0) & (values < SYSMISS)):
        raise Unsupported("frmttable statmat() requires nonempty, nonnegative, finite cells")

    rows = tuple(tuple(f"{value:.2f}" for value in row) for row in values)
    widths = column_widths(rows)
    width = sum(widths) + 2 * len(widths)
    if min(widths) != max(widths) or width != it.linesize() - 1:
        raise Unsupported("frmttable display requires equal-width columns filling the line")
    tables = getattr(it, "outreg_tables", {})
    if table_name in tables:
        raise Unsupported(f"frmttable store(): table {table_name} already exists")

    tables[table_name] = MatrixTable(rows)
    it.outreg_tables = tables
    rule = "-" * width
    it.print()
    it.print(rule)
    for row in rows:
        it.print("".join(center_cell(cell, column + 2) for cell, column in zip(row, widths)))
    it.print(rule)
    it.print()
