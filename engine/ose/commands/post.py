"""postfile, post, postclose, postutil clear: build a dataset one row at a time.

Rows are kept in memory and the .dta is written by `postclose`. Anything outside the forms below is refused.
"""
import ntpath
import os
import re

import numpy as np

from .. import missing as M
from ..dataset import Dataset, Variable, fits, to_float32
from ..dta import write_dta
from ..errors import StataError, Unsupported
from ..interp import command
from ..syntax import find_keyword, parse_options, scan, split_top, unquote
from .core import path_of

NUM_TYPES = ("byte", "int", "long", "float", "double")
NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,31}$")
TYPE = re.compile(r"^(byte|int|long|float|double|str[0-9]+|strL)$")
MAX_STR = 2045


class _Post:
    """One open postfile handle."""

    def __init__(self, path, columns):
        self.path = path
        self.columns = columns      # [(name, type)]
        self.rows = []              # one list of Python values per posted row


def _handles(it):
    if not hasattr(it, "postfiles"):
        it.postfiles = {}
    return it.postfiles


def _columns(text):
    """`type name`, `type(name name)` and bare `name` items, left to right. A type covers only what it is attached to."""
    toks = re.findall(r"\(|\)|[^\s()]+", text)
    cols = []
    i = 0
    while i < len(toks):
        t = toks[i]
        if t in ("(", ")"):
            raise StataError("invalid syntax", 198)
        if TYPE.match(t) and i + 1 < len(toks) and (toks[i + 1] == "(" or NAME.match(toks[i + 1])):
            if t == "strL":
                raise Unsupported("postfile with strL")
            if toks[i + 1] == "(":
                j = toks.index(")", i + 2) if ")" in toks[i + 2:] else -1
                if j < 0:
                    raise StataError("invalid syntax", 198)
                names = toks[i + 2:j]
                i = j + 1
            else:
                names = [toks[i + 1]]
                i += 2
            cols.extend((n, t) for n in names)
            continue
        cols.append((t, "float"))
        i += 1
    if not cols:
        raise StataError("invalid syntax", 198)
    seen = set()
    for name, typ in cols:
        if not NAME.match(name):
            raise StataError(f"{name} invalid name", 198)
        if name in seen:
            raise StataError(f"variable {name} already defined", 110)
        seen.add(name)
        if typ.startswith("str") and not 1 <= int(typ[3:]) <= MAX_STR:
            raise StataError(f"{typ} invalid type", 198)
    return cols


@command("postfile")
def cmd_postfile(it, rest):
    main, opts = split_top(rest, ",")
    options = parse_options(opts or "")
    if "every" in options:
        raise Unsupported("postfile, every()")
    for key in options:
        if key != "replace":
            raise StataError(f"option {key} not allowed", 198)
    replace = "replace" in options
    k = find_keyword(main, "using")
    if k < 0:
        raise StataError("using required", 100)
    head, tail = main[:k].strip(), main[k + 5:].strip()
    if not tail:
        raise StataError("invalid file specification", 198)
    m = re.match(r"^(\S+)\s*(.*)$", head, re.S)
    if not m or not NAME.match(m.group(1)):
        raise StataError("invalid syntax", 198)
    handle = m.group(1)
    cols = _columns(m.group(2))
    fname = unquote(tail)
    if not ntpath.splitext(fname)[1]:
        fname += ".dta"
    handles = _handles(it)
    if handle in handles:
        raise StataError(f"postfile handle {handle} is already open", 198)
    path = path_of(it, fname)
    exists = os.path.exists(path)
    if exists and not replace:
        raise StataError(f"file {fname} already exists", 602)
    if not os.path.isdir(os.path.dirname(os.path.abspath(path))):
        raise StataError(f"file {fname} could not be opened", 603)
    if not exists and replace and path in it.tempfiles:
        # Witnessed (HNPXO1, 51WMNS): `replace` on a tempfile that is not there yet prints this note, as `save` does.
        # No open log shows `replace` on another new file, so the note is printed for tempfiles only.
        it.print(f"(file {fname} not found)")
    handles[handle] = _Post(path, cols)


def _paren_groups(text):
    """The top-level `(...)` groups of a post command's expression list, or None when anything else is between them."""
    out = []
    start = None
    for i, c, d, q in scan(text):
        if q:
            continue
        if c == "(" and d == 1:
            start = i
        elif c == ")" and d == 0 and start is not None:
            out.append(text[start + 1:i])
            start = None
        elif d == 0 and not c.isspace():
            return None
    return out if start is None else None


def _convert(it, name, typ, value):
    """A value as the column stores it, or a clear error."""
    if typ.startswith("str"):
        if not isinstance(value, str):
            raise StataError(f"type mismatch: {name} is {typ}", 109)
        width = int(typ[3:])
        if len(value.encode("utf-8", "surrogateescape")) > width:
            raise StataError(f"string value too long for {name} ({typ})", 198)
        return value
    if isinstance(value, str):
        raise StataError(f"type mismatch: {name} is {typ}", 109)
    v = float(value)
    if v >= M.SYSMISS:
        return v
    if typ == "float":
        return float(to_float32([v])[0])
    if typ == "double":
        return v
    if v != np.floor(v) or not fits([v], typ):
        raise StataError(f"{v:g} does not fit {name} ({typ})", 198)
    return v


@command("post")
def cmd_post(it, rest):
    m = re.match(r"^(\S+)\s*(.*)$", rest.strip(), re.S)
    if not m:
        raise StataError("invalid syntax", 198)
    handle, body = m.group(1), m.group(2)
    handles = _handles(it)
    if handle not in handles:
        raise StataError(f"postfile handle {handle} is not open", 198)
    exprs = _paren_groups(body)
    if exprs is None:
        raise Unsupported("post with an expression that is not in parentheses")
    post = handles[handle]
    if len(exprs) != len(post.columns):
        raise StataError(f"post {handle}: {len(exprs)} expressions for {len(post.columns)} variables", 198)
    row = []
    for (name, typ), text in zip(post.columns, exprs):
        row.append(_convert(it, name, typ, it.eval_scalar_expr(text)))
    post.rows.append(row)


@command("postclose")
def cmd_postclose(it, rest):
    handle = rest.strip()
    if not handle or " " in handle:
        raise StataError("invalid syntax", 198)
    handles = _handles(it)
    if handle not in handles:
        raise StataError(f"postfile handle {handle} is not open", 198)
    post = handles.pop(handle)
    variables = []
    for j, (name, typ) in enumerate(post.columns):
        col = [r[j] for r in post.rows]
        if typ.startswith("str"):
            data = np.array(col, dtype=object)
        else:
            data = np.array(col, dtype=np.float64)
        variables.append(Variable(name, typ, data))
    ds = Dataset(variables)
    ds._N = len(post.rows)
    write_dta(ds, post.path)


@command("postutil")
def cmd_postutil(it, rest):
    words = rest.split()
    if words == ["clear"]:
        _handles(it).clear()
        return
    raise Unsupported(f"postutil {rest}".strip())
