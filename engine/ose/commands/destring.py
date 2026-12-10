"""Convert string columns in place: the named ones, or every variable when none is named."""

from decimal import Decimal, InvalidOperation
import re

import numpy as np

from .. import missing as M
from ..dataset import default_format, fits
from ..errors import Unsupported
from ..interp import command
from ..macro import NAME
from .importdelim import NUMBER


TEXT_MARKER = re.compile(r"[A-Za-z]+")
# Characters a number can never contain. A value with one of these is not a number under either
# reading of the rule (character scan or full parse); a value without one that still fails to parse
# (e.g. "1-2", "e", " 5") is outside the witnessed cases and refuses.
NOT_NUMERIC = re.compile(r"[^0-9.+\-eEdD\s]")
EXTENDED_MISSING = re.compile(r"\.[a-z]")


class _NoReplace:
    """A string column that keeps its text because a value is certainly not a number."""


@command("destring")
def cmd_destring(it, rest):
    varlist, _, options = rest.partition(",")
    names = varlist.split()
    opts = sorted(options.split())
    force = opts == ["force", "replace"]
    if not force and opts != ["replace"]:
        raise Unsupported("destring supports replace with optional force")
    if not names:
        # K60W5D log lines 98-269: `destring, replace` reports every variable in dataset order.
        if force:
            raise Unsupported("destring with no variable names and force")
        variables = list(it.ds.vars)
    else:
        if any(NAME.fullmatch(name) is None or name in {"_all", "if", "in", "using"} for name in names):
            raise Unsupported("destring requires explicit variable names")
        variables = [it.ds.find(name) for name in names]
        if any(var.name != name for var, name in zip(variables, names)):
            # A unique abbreviation resolves in Stata; its output here is unwitnessed.
            raise Unsupported("destring with an abbreviated variable name")
    conversions = {}
    for var in variables:
        if not var.isstr:
            continue
        if var.name in conversions:
            raise Unsupported("destring with a repeated string variable")
        conversions[var.name] = _convert(var.data, force=force)
    keep = {name for name, result in conversions.items() if result is _NoReplace}
    for name in keep:
        del conversions[name]

    # Validate every column before changing data or printing conversion messages.
    if conversions:
        it.ds.sortedby = it.ds.sortedby[:it.ds._first_dropped(conversions)]
        it.ds.changed = True
    for var in variables:
        if var.name in keep:
            # K60W5D log: a string column with a non-number value keeps its text.
            it.print(f"{var.name}: contains nonnumeric characters; no replace")
            continue
        if var.name not in conversions:
            # EX9SDT (force) and K60W5D (no force) logs show this line for a numeric variable.
            it.print(f"{var.name} already numeric; no replace")
            continue
        var.type, var.data, missing = conversions[var.name]
        var.format = default_format(var.type)
        # EX9SDT log lines 4755, 4759, 4795 and 4798 show both empty-string cases.
        chars = "contains nonnumeric characters" if force else "all characters numeric"
        it.print(f"{var.name}: {chars}; replaced as {var.type}")
        if missing:
            word = "value" if missing == 1 else "values"
            it.print(f"({missing:,} missing {word} generated)")


def _convert(tokens, *, force):
    values = np.empty(len(tokens), dtype=np.float64)
    missing = 0
    fractional = False
    if not force:
        if any(EXTENDED_MISSING.fullmatch(token) for token in tokens):
            raise Unsupported("destring of an extended missing-value code")
        if any(NOT_NUMERIC.search(token) for token in tokens):
            return _NoReplace
    for i, token in enumerate(tokens):
        # K60W5D: "." strings (an author's "NA" replaced by ".") are counted as generated missing values.
        is_missing = bool(TEXT_MARKER.fullmatch(token)) if force else token in ("", ".")
        if is_missing:
            values[i] = M.SYSMISS
            missing += 1
            continue
        if NUMBER.fullmatch(token) is None:
            if not force:
                raise Unsupported("destring without force requires decimal numbers or empty strings")
            raise Unsupported("destring token outside decimal numbers and plain text markers")
        value = float(token)
        if abs(value) > M.MAXDOUBLE:
            raise Unsupported("destring number outside the supported range")
        if value.is_integer():
            try:
                exact = Decimal(token)
            except InvalidOperation as error:
                raise Unsupported("destring number outside the supported range") from error
            if exact != value:
                raise Unsupported("destring number rounded to a different integer")
        else:
            fractional = True
        values[i] = value

    if force and not 0 < missing < len(values):
        raise Unsupported("destring requires mixed numeric and text values in each string column")
    if force and fits(values, "byte"):
        return "byte", values, missing
    if not force and not fractional and missing < len(values):
        # K60W5D: whole numbers without force become byte, or int when byte cannot hold them.
        for storage in ("byte", "int"):
            if fits(values, storage):
                return storage, values, missing
    with np.errstate(over="ignore"):
        if fractional and not fits(values, "float"):
            return "double", values, missing
    raise Unsupported("destring storage type outside the witnessed cases")
