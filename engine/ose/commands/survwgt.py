"""`survwgt rake BASEWT, by(v) totvars(t) generate(new)`: raking weights over ONE margin.

With one margin, iterative proportional fitting finishes in a single pass and equals post-stratification,
so no convergence rule is needed. More than one `by()` variable would need that rule, which the open logs do
not show: it raises `Unsupported`. See docs/estimators/survwgt.md.
"""
import re

import numpy as np

from .. import missing as M
from ..dataset import Variable, to_float32
from ..errors import StataError, Unsupported
from ..interp import command
from ..syntax import opt_lookup, parse_standard

SPEC = "BY() TOTvars() GENerate()"


def rake_one_margin(base, groups, totals):
    """Post-stratified weights: base * total(group) / sum of base over the group.

    base: float array; groups: array of category values; totals: per-row margin total. Rows whose category,
    base weight or total is missing get a missing weight. A category whose rows do not share one total, or
    whose base weights sum to zero, raises Unsupported (the log shows neither).
    """
    out = np.full(len(base), M.SYSMISS)
    usable = ~M.is_missing(groups) & ~M.is_missing(base)
    for category in np.unique(groups[usable]):
        rows = usable & (groups == category)
        values = np.unique(totals[rows])
        if len(values) != 1 or M.is_missing(values[0]):
            raise Unsupported("survwgt: margin totals differ or are missing within a category")
        denominator = float(np.sum(base[rows]))
        if denominator == 0:
            raise Unsupported("survwgt: base weights sum to zero in a category")
        out[rows] = base[rows] * values[0] / denominator
    return out


@command("survwgt", 7)
def cmd_survwgt(it, rest):
    p = parse_standard(rest, using=False)
    if p.if_ is not None or p.in_ is not None or p.weight or p.exp is not None:
        raise Unsupported("survwgt qualifiers")
    words = p.varlist.split()
    if not words:
        raise StataError("invalid syntax", 198)
    if words[0] != "rake":
        raise Unsupported(f"survwgt {words[0]}")
    if len(words) != 2:
        raise Unsupported("survwgt rake needs exactly one base weight variable")
    found = {}
    for name, value in p.options.items():
        try:
            option, = opt_lookup({name: value}, SPEC)
        except StataError:
            raise Unsupported(f"option {name}") from None
        if option in found or value is True or not str(value).strip():
            raise StataError(f"invalid option {name}", 198)
        found[option] = str(value).strip()
    for needed in ("by", "totvars", "generate"):
        if needed not in found:
            raise StataError(f"option {needed}() required", 198)
    by_names, tot_names = found["by"].split(), found["totvars"].split()
    if len(by_names) != 1 or len(tot_names) != 1:
        raise Unsupported("survwgt rake over more than one margin")
    new = found["generate"]
    if not re.fullmatch(r"[^\W\d]\w{0,31}", new):
        raise StataError(f"{new} invalid name", 198)

    ds = it.ds
    base = ds.find(words[1]).data if not ds.find(words[1]).isstr else None
    group, total = ds.find(by_names[0]), ds.find(tot_names[0])
    if base is None or group.isstr or total.isstr:
        raise StataError("type mismatch", 109)
    if ds.has(new):
        raise StataError(f"variable {new} already defined", 110)
    weights = rake_one_margin(base, group.data, total.data)
    ds.add(Variable(new, "double", weights))
