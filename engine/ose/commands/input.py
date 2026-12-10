"""Enter numeric data from a suppressed do-file block."""
import re

import numpy as np

from .. import missing as M
from ..dataset import NUMERIC, Variable
from ..errors import Unsupported
from ..interp import command
from .data import store_values

NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,31}")
STRING_TYPE = re.compile(r"str(?:[0-9]+|L)?")
NUMBER = re.compile(r"[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
MISSING = {".": M.SYSMISS, **{"." + letter: value for letter, value in M.EXT.items()}}


@command("input")
def cmd_input(it, rest):
    if not it.quiet:
        raise Unsupported("input with output shown")
    block = it.input_block
    if block is None or block.close is None:
        raise Unsupported("input without an end line in the same do-file")
    if block.head.semicolon or block.close.semicolon:
        raise Unsupported("input with a semicolon delimiter")
    if it.ds.vars or it.ds.N:
        raise Unsupported("input requires an empty dataset")
    names = rest.split()
    if (not names or len(set(names)) != len(names)
            or any(not NAME.fullmatch(name) or name in NUMERIC or STRING_TYPE.fullmatch(name)
                   for name in names)):
        raise Unsupported("input requires distinct untyped numeric variable names and no options")

    rows = []
    for line in block.body:
        if not line.text:
            continue
        fields = line.text.split()
        if line.semicolon or len(line.raw) != 1 or len(fields) != len(names):
            raise Unsupported(f"input row at line {line.lineno} requires {len(names)} numeric fields")
        rows.append([_number(field, line.lineno) for field in fields])

    typ = it.settings["type"]
    columns = np.asarray(rows, dtype=np.float64).reshape(-1, len(names)).T
    for name, column in zip(names, columns):
        it.ds.add(Variable(name, typ, store_values(typ, column)))


def _number(field, lineno):
    if field in MISSING:
        return MISSING[field]
    if NUMBER.fullmatch(field):
        value = float(field)
        if abs(value) <= M.MAXDOUBLE:
            return value
    raise Unsupported(f"input row at line {lineno} has an invalid numeric field")
