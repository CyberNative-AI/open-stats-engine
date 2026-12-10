"""genl: a community command that makes a new variable from an expression and gives it a label.

Witnessed form only (3KKGGB, Dataverse log 6054477, six echoes: lines 20, 22, 24, 113, 135, 142):
`genl NEWVAR=EXP` prints nothing, not even the missing-values note `generate` prints. The engine makes the
values the way `generate` does, says nothing, and leaves the label unwitnessed: no published log shows it, so
anything that reads it refuses. Later output that uses the values (3KKGGB's tables) is what checks them.
Type prefixes, `if`/`in`, options and string results refuse. The package's source was not read.
"""
import re

from ..dataset import UnwitnessedLabel
from ..errors import Unsupported
from ..interp import command
from .data import cmd_generate

FORM = re.compile(r"\s*([A-Za-z_][A-Za-z0-9_]{0,31})\s*=\s*(\S.*)", re.S)


@command("genl", 4)
def cmd_genl(it, rest):
    hit = FORM.fullmatch(rest)
    if not hit or re.search(r"(?:^|[\s)])(?:if|in)\s", " " + hit[2]) or "," in hit[2]:
        raise Unsupported("genl other than `genl newvar=exp` (only that form is witnessed)")
    name = hit[1]
    it.quiet += 1
    try:
        cmd_generate(it, rest)
    finally:
        it.quiet -= 1
    var = it.ds.var(name)
    if var.isstr:
        it.ds.drop_vars([name])
        raise Unsupported("genl with a string result (only numeric results are witnessed)")
    var.label = UnwitnessedLabel("the variable label genl writes (no published log shows it)")
