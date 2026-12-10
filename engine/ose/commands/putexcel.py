"""Write bounded putexcel and export excel forms into a session's workbook."""

import hashlib
import math
import os
import re
import tempfile
from pathlib import Path

from .. import expr, xlsx
from ..errors import StataError, Unsupported
from ..interp import command
from ..missing import SYSMISS
from ..syntax import _match, split_top, unquote
from .core import path_of, publish_new
from .fmtconfirm import require_export_format

QUOTED = r'(?:"[^"]+"|`"(?:(?!"\').)+"\')'
SHEET = rf"sheet\(({QUOTED})\)"
ADDRESS = re.compile(r"([A-Z]{1,3})([1-9][0-9]{0,6})\s*=\s*\(")


def _destination(it, quoted):
    name = unquote(quoted)
    if any(ord(char) < 32 for char in name) or not name.endswith(".xlsx"):
        raise Unsupported("Excel output requires a .xlsx path")
    return name, Path(path_of(it, name)).resolve()


def _sheet_name(quoted):
    name = unquote(quoted)
    if (len(name.encode("utf-16-le", errors="surrogatepass")) > 62
            or any(ord(char) < 32 or char in "[]:*?/\\" for char in name)
            or name.startswith("'") or name.endswith("'")):
        raise Unsupported("Excel sheet name outside spreadsheet limits")
    xlsx.xml_text(name)
    return name


def _digest(path):
    try:
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").digest()
    except FileNotFoundError:
        return None


def _current_sheets(it, path):
    prior = getattr(it, "excel_workbooks", {}).get(path)
    if prior is None:
        if path.exists():
            raise Unsupported("Excel workbook was not created in this session")
        return None, {}
    digest, sheets = prior
    if _digest(path) != digest:
        raise Unsupported("Excel workbook changed outside this session")
    return digest, sheets


def _write(it, path, digest, sheets, overwrite=False):
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            xlsx.write(stream, sheets)
        new_digest = _digest(temporary)
        if overwrite:
            os.replace(temporary, path)
        elif digest is None:
            try:
                publish_new(temporary, path)
            except FileExistsError:
                raise Unsupported("Excel workbook appeared before the write") from None
        else:
            if _digest(path) != digest:
                raise Unsupported("Excel workbook changed before the write")
            os.replace(temporary, path)
        it.excel_workbooks = {**getattr(it, "excel_workbooks", {}), path: (new_digest, sheets)}
    except OSError as exc:
        raise StataError(f"Excel workbook could not be saved: {path.name}", 603) from exc
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _value(text):
    node = expr.parse(text.strip())
    if node.k == "str":
        return node.a[0]
    if node.k == "num":
        value = node.a[0]
    elif node.k == "neg" and node.a[0].k == "num" and node.a[0].a[0] < SYSMISS:
        value = -node.a[0].a[0]
    else:
        raise Unsupported("putexcel cell expressions require a scalar value after expansion")
    if not math.isfinite(value) or abs(value) >= SYSMISS:
        raise Unsupported("putexcel cell expressions require a finite nonmissing number")
    return value


def _cells(body, bold):
    cells = {}
    while body:
        match = ADDRESS.match(body)
        if match is None:
            raise Unsupported("putexcel requires cell=(value) assignments")
        letters, row_text = match.groups()
        row, column = int(row_text), 0
        for letter in letters:
            column = column * 26 + ord(letter) - 64
        address = (row, column)
        if row > xlsx.MAX_ROW or column > xlsx.MAX_COL or address in cells:
            raise Unsupported("putexcel cell address is out of range or repeated")
        stop = _match(body, match.end() - 1)
        if body[stop + 1:] and not body[stop + 1].isspace():
            raise Unsupported("putexcel cell assignments must be separated by whitespace")
        cells[address] = _value(body[match.end():stop]), bold
        body = body[stop + 1:].lstrip()
    return cells


@command("putexcel")
def cmd_putexcel(it, rest):
    body, options = split_top(rest)
    body, options = body.strip(), (options or "").strip()
    selection = re.fullmatch(rf"set\s+({QUOTED})", body)
    if selection:
        option = re.fullmatch(rf"{SHEET}\s+replace", options)
        if option is None:
            raise Unsupported("putexcel set requires sheet(name) replace")
        name, path = _destination(it, selection[1])
        sheet = _sheet_name(option[1])
        it.excel_target = name, path, sheet, True
        it.print("note: file will be replaced when the first putexcel command is issued.")
        return

    target = getattr(it, "excel_target", None)
    if not body or options not in ("", "bold") or target is None:
        raise Unsupported("putexcel requires a selected workbook and optional bold")
    cells = _cells(body, options == "bold")
    name, path, sheet, replace = target
    # `replace` discards whatever the file held, so its earlier contents never matter.
    digest, sheets = (None, {}) if replace else _current_sheets(it, path)
    result = {**sheets, sheet: {**sheets.get(sheet, {}), **cells}}
    _write(it, path, digest, result, overwrite=replace)
    it.excel_target = name, path, sheet, False
    it.print(f"file {name} saved")


@command("export")
def cmd_export(it, rest):
    body, options = split_top(rest)
    it.ds.require_row_order("export")
    file = re.fullmatch(rf"excel\s+using\s+({QUOTED})", body.strip())
    option = re.fullmatch(rf"{SHEET}\s+firstrow\(variables\)\s+sheetreplace", (options or "").strip())
    if file is None or option is None:
        raise Unsupported("export supports excel with sheet(name) firstrow(variables) sheetreplace")
    name, path = _destination(it, file[1])
    sheet = _sheet_name(option[1])
    digest, sheets = _current_sheets(it, path)
    if not sheets or any(sheet.casefold() == other.casefold() for other in sheets):
        raise Unsupported("export excel requires a new sheet in the session's existing workbook")
    if any(var.vlabel or re.match(r"%-?[td]", var.format) for var in it.ds.vars):
        # Labelled and date-formatted columns are not exported as their stored numbers.
        raise Unsupported("export excel of value-labelled or date-formatted variables")
    if not it.ds.vars or len(it.ds.vars) > xlsx.MAX_COL or it.ds.N >= xlsx.MAX_ROW:
        raise Unsupported("export excel dataset exceeds the supported spreadsheet dimensions")

    for var in it.ds.vars:
        require_export_format(var)

    cells = {(1, index): (var.name, False) for index, var in enumerate(it.ds.vars, 1)}
    for index, var in enumerate(it.ds.vars, 1):
        for row, value in enumerate(var.data, 2):
            if (var.isstr and value) or (not var.isstr and value < SYSMISS):
                cells[(row, index)] = value, False
    _write(it, path, digest, {**sheets, sheet: cells})
    it.print(f"file {name} saved")
