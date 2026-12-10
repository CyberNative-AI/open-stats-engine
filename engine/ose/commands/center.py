"""center (community package): new variables holding each variable minus its mean.

Record: docs/estimators/center.md. Only the plain form `center varlist` is built; every option, `if`/`in`
and weights refuse.

Witnessed (G1UYL0, three author logs): the command prints nothing, and the later lines read the new
variables as `c_<name>` and generate from them without error.
Inferred: the new variables are stored as `float`. Authors who wanted double precision wrote the
package's `double` option (4877006, four echoes), so the default is not double.
Unwitnessed: the label the new variables carry. It refuses where it would be read (describe, a
labelled table, save). Whether the mean of each variable is taken on its own non-missing rows or on
rows where all listed variables are present is not shown either, so a varlist whose missing rows
differ between its variables refuses; with equal missing rows both readings give the same values.
"""

import numpy as np

from .. import missing as M
from ..dataset import UnwitnessedLabel, Variable
from ..errors import Unsupported
from ..interp import command
from .data import store_values

PREFIX = "c_"
NAME_MAX = 32


@command("center")
def cmd_center(it, rest):
    text = rest.strip()
    if any(c in text for c in ",[]") or any(w in ("if", "in", "using") for w in text.split()):
        raise Unsupported("center with options, weights, if or in")
    tokens = text.split()
    if any(not any(c in t for c in "*?~-") and t != "_all" and not it.ds.has(t) for t in tokens):
        # An abbreviated name resolves in the package's syntax; the new variable's name for it is unwitnessed.
        raise Unsupported("center with an abbreviated variable name")
    names = it.ds.expand_varlist(tokens)
    if not names:
        raise Unsupported("center without a varlist")
    variables = [it.ds.var(n) for n in names]
    if len(set(names)) != len(names):
        raise Unsupported("center with a repeated variable")
    if any(v.isstr for v in variables):
        raise Unsupported("center of a string variable")
    new = [PREFIX + n for n in names]
    if any(len(n) > NAME_MAX for n in new):
        raise Unsupported("center new name longer than 32 characters")
    if any(it.ds.has(n) for n in new):
        # The package's message or replacement rule for an existing c_ name is unwitnessed.
        raise Unsupported("center with an existing c_ variable")
    present = [v.data < M.SYSMISS for v in variables]
    if any(not np.array_equal(present[0], p) for p in present[1:]):
        raise Unsupported("center over variables with different missing rows (sample rule unwitnessed)")
    columns = []
    for v, ok in zip(variables, present):
        out = np.full(it.ds.N, M.SYSMISS)
        if ok.any():
            x = v.data[ok]
            out[ok] = x - x.mean()
        columns.append(out)
    for name, src, out in zip(new, variables, columns):
        it.ds.add(Variable(name, "float", store_values("float", out),
                           label=UnwitnessedLabel(f"variable label written by center ({src.name})")))
