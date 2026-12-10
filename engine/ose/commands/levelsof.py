"""Store sorted, distinct levels in a local macro for quiet calls."""

import re

from ..errors import Unsupported
from ..interp import command
from ..macro import NAME
from ..missing import SYSMISS
from ..syntax import parse_standard
from .data import row_mask
from .fmtconfirm import require_default_format, require_integer_format


@command("levelsof")
def cmd_levelsof(it, rest):
    parsed = parse_standard(rest, using=False)
    local = parsed.options.get("local")
    if (not it.quiet or it.by is not None or parsed.weight or parsed.exp is not None
            or not NAME.fullmatch(parsed.varlist)
            or not re.fullmatch(r"\s*local\([^()]+\)\s*", parsed.opt_text)
            or not isinstance(local, str) or not NAME.fullmatch(local.strip())
            or len(local.strip()) > 32):
        raise Unsupported("levelsof requires a quiet single-variable call with local(name)")

    var = it.ds.var(parsed.varlist)
    levels = var.data[row_mask(it, parsed)]
    if var.isstr:
        require_default_format(var, "levelsof")
        values = sorted(set(levels) - {""})
        if any(any(char in value for char in ('"', "`", "$", "\r", "\n")) for value in values):
            raise Unsupported("levelsof string levels with macro or quote delimiters")
        rendered = [f'`"{value}"\'' for value in values]
    else:
        values = sorted(set(levels[levels < SYSMISS]))
        require_integer_format(var, values, "levelsof")
        if any(not value.is_integer() or abs(value) >= 1e15 for value in values):
            raise Unsupported("levelsof numeric levels need an established integer representation")
        rendered = [str(int(value)) for value in values]

    it.locals[local.strip()] = " ".join(rendered)
