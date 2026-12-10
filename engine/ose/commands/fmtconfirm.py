"""Set display metadata and check variables or files without printing."""

import os
import re
import stat

from .. import missing as M
from ..dataset import default_format
from ..errors import StataError, Unsupported
from ..interp import command
from ..macro import NAME

NUMERIC_FORMAT = re.compile(r"%-?0?([1-9][0-9]{0,3})([.,])([0-9]{1,4})([fg])(c?)")
AUTOMATIC_INTEGER = re.compile(r"%([1-9][0-9]{0,3})\.0g")
STRING_FORMAT = re.compile(r"%-?[1-9][0-9]{0,3}s")
DATE_FORMAT = re.compile(r"%-?(?:t[dmqw]|d)(.*)")
DATE_SUFFIX = re.compile(
    r"(?:CC|cc|YY|yy|JJJ|jjj|Month|Mon|month|mon|NN|nn|DD|dd|"
    r"DAYNAME|Dayname|Day|Da|day|da|h|q|WW|ww|[.,:/_ +\\-]|![^\x00-\x1f\x7f])*"
)
OTHER_FORMAT = re.compile(r"%(?:-?0?[1-9][0-9]*[.,][0-9]+e|21x|16[HL]|8[HL]|"
                          r"-?t[cChygb]\S*|~[1-9][0-9]*s)")
FILE = re.compile(r'(?:"[^"\r\n]+"|`"[^\r\n]+"\')')
VARLIST_TOKEN = re.compile(r"(?:[A-Za-z_*?~][A-Za-z0-9_*?~]*(?:-[A-Za-z_][A-Za-z0-9_]*)?|-)")


def require_export_format(var):
    # Pinned in docs/estimators/xlsx.md: a numeric cell holds the stored number and a
    # text cell the string, so these display formats change nothing in the workbook.
    if var.isstr:
        if STRING_FORMAT.fullmatch(var.format):
            return
    elif NUMERIC_FORMAT.fullmatch(var.format):
        return
    raise Unsupported(f"export excel with display format {var.format} on {var.name}")


def require_default_format(var, renderer):
    if var.format != default_format(var.type):
        raise Unsupported(f"{renderer} with display format {var.format} on {var.name}")


def require_integer_format(var, values, renderer, *, render_width=None):
    # For short integers, an automatic %g format changes only field padding,
    # which these renderers supply independently.
    if var.format == default_format(var.type):
        return
    general = AUTOMATIC_INTEGER.fullmatch(var.format)
    if not var.isstr and general:
        width = int(general[1])
        if render_width is not None:
            width = min(width, render_width)
        if all(value >= M.SYSMISS or
               (float(value).is_integer() and len(str(int(value))) < width)
               for value in values):
            return
    require_default_format(var, renderer)


def _string_format(spec):
    if STRING_FORMAT.fullmatch(spec):
        return True
    if numeric := NUMERIC_FORMAT.fullmatch(spec):
        width, decimal, places, notation, commas = numeric.groups()
        if int(places) >= int(width):
            raise StataError(f"invalid display format {spec}", 198)
        if decimal == "," or (notation == "g" and not commas and int(places) != 0):
            raise Unsupported(f"format {spec}")
        return False
    if date := DATE_FORMAT.fullmatch(spec):
        if len(spec.encode("utf-8")) <= 56 and DATE_SUFFIX.fullmatch(date[1]):
            return False
    if OTHER_FORMAT.fullmatch(spec):
        raise Unsupported(f"format {spec}")
    raise StataError(f"invalid display format {spec}", 198)


@command("format")
def cmd_format(it, rest):
    names, marker, suffix = rest.partition("%")
    if not marker or not names.strip() or not names[-1].isspace():
        raise Unsupported("format requires a variable list followed by a display format")
    spec = marker + suffix
    string_format = _string_format(spec)
    variables = [it.ds.var(name) for name in it.ds.expand_varlist(names.split())]
    for var in variables:
        if var.isstr != string_format:
            raise StataError(f"display format {spec} does not match the type of {var.name}", 109)
    if any(var.format != spec for var in variables):
        for var in variables:
            var.format = spec
        it.ds.changed = True


def _new_variables(ds, names):
    from .importdelim import RESERVED

    seen = set(ds.names())
    for name in names:
        if not NAME.fullmatch(name) or len(name) > 32 or name in RESERVED:
            raise StataError("", 198)
        if name in seen:
            raise StataError("", 110)
        seen.add(name)


def _check_file(it, spec):
    from .core import path_of

    if spec and not spec.startswith(('"', '`"')):
        # Every census use quotes the name; an unquoted name must not read as a failed check.
        raise Unsupported("confirm file with an unquoted file name")
    if not FILE.fullmatch(spec) or "\x00" in spec:
        raise StataError("", 7)
    try:
        path = path_of(it, spec, author_rule=False)
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise StataError("", 603)
        finally:
            os.close(fd)
    except (FileNotFoundError, NotADirectoryError) as exc:
        raise StataError("", 601) from exc
    except OSError as exc:
        raise StataError("", 603) from exc


def _check_variables(ds, kind, names):
    if not names:
        raise StataError("", 111 if kind == "variable" else 7)
    if kind == "new":
        _new_variables(ds, names)
        return
    if any(not VARLIST_TOKEN.fullmatch(name) for name in names):
        raise StataError("", 198)
    expanded = ds.expand_varlist(names)
    if not expanded:
        raise StataError("", 111)
    if kind in ("numeric", "string"):
        if any(ds.var(name).isstr != (kind == "string") for name in expanded):
            raise StataError("", 7)


@command("confirm")
def cmd_confirm(it, rest):
    file = re.fullmatch(r"file(?:\s+(.*))?", rest)
    variable = re.fullmatch(r"(?:(numeric|string|new)\s+)?variable(?:\s+(.*))?", rest)
    if file is None and (variable is None or "," in (variable[2] or "")):
        raise Unsupported("confirm form")
    try:
        if file is not None:
            _check_file(it, file[1] or "")
        else:
            _check_variables(it.ds, variable[1] or "variable", (variable[2] or "").split())
    except Unsupported:
        raise
    except StataError as exc:
        if not it.capture_depth:
            raise Unsupported("confirm failure without an author-log message") from exc
        raise
