"""Row-level coefficient contrasts and delta-method standard errors."""
import re

import numpy as np

from .. import missing as M
from ..dataset import UnwitnessedLabel, Variable
from ..errors import StataError, Unsupported
from ..expr import Node, parse
from ..interp import command
from ..macro import NAME
from ..syntax import parse_standard
from .data import _storage_for_new, store_values
from .fmtconfirm import _new_variables


def _arm(node):
    match node:
        case Node(k="bin", a=(
            "+", Node(k="coef", a=("_b", intercept)),
            Node(k="bin", a=("*", Node(k="coef", a=("_b", slope)), Node(k="var", a=(covariate,)))),
        )):
            return intercept, slope, covariate
    raise Unsupported("predictnl requires a coefficient contrast in the form (b + b*x) - (b + b*x)")


@command("predictnl")
def cmd_predictnl(it, rest):
    p = parse_standard(rest, using=False)
    option = re.fullmatch(r"se\s*\(\s*(\S+?)\s*\)", p.opt_text.strip())
    if p.exp is None or p.if_ is not None or p.in_ is not None or p.weight or option is None:
        raise Unsupported("predictnl requires newvar = (b + b*x) - (b + b*x), se(newse)")
    name, se_name = p.varlist, option[1]
    _new_variables(it.ds, (name, se_name))

    if not it.e:
        raise StataError("last estimates not found", 301)
    fit = it.e
    if fit.get("cmd") != "regress" or fit.get("vce") != "robust" or fit.get("wtype"):
        raise Unsupported("predictnl requires unweighted robust regress")

    expression = parse(p.exp)
    if expression.k != "bin" or expression.a[0] != "-":
        raise Unsupported("predictnl requires (b + b*x) - (b + b*x)")
    # The expression parser also accepts equation-qualified coefficient references
    # and joins the tokens inside brackets. This form requires a single literal name.
    if any(not NAME.fullmatch(ref.strip()) for ref in re.findall(r"\[([^\[\]]*)\]", p.exp)):
        raise Unsupported("predictnl requires unqualified coefficient names")
    left, left_slope, covariate = _arm(expression.a[1])
    right, right_slope, right_covariate = _arm(expression.a[2])
    if covariate != right_covariate or not NAME.fullmatch(covariate):
        raise Unsupported("predictnl requires the same numeric variable in both terms")

    var = it.ds.find(covariate, abbrev=False)
    if var.isstr:
        raise StataError("type mismatch", 109)
    coef_names = fit["_colnames"]
    try:
        cols = [coef_names.index(coef) for coef in (left, left_slope, right, right_slope)]
    except ValueError as exc:
        raise Unsupported(f"predictnl coefficient absent from stored regress results ({exc})") from exc
    b = fit["_b"][cols]
    V = fit["V"][np.ix_(cols, cols)]

    valid = np.isfinite(var.data) & ~M.is_missing(var.data)
    x = var.data[valid]
    if not x.size:
        raise Unsupported("predictnl with no valid prediction rows")
    # Census (11-27, counts only, 2,091 logs): 17 predictnl echoes in 4 logs, none
    # followed by a missing-values note. What prints when the column has missing
    # rows is unwitnessed either way, so those rows refuse before any change.
    if x.size != it.ds.N:
        raise Unsupported("predictnl with missing values in the expression's variable "
                          "(the note printed for them has no published witness)")
    ones = np.ones_like(x)
    weights = np.column_stack((ones, x, -ones, -x))
    with np.errstate(over="ignore", invalid="ignore"):
        values = weights @ b
        variance = np.einsum("ij,jk,ik->i", weights, V, weights)
    # The constant-prediction warning appears in one census log only (not open), in
    # a lowercase form; matching rules section 8.2 prints only open-witnessed text.
    if np.all(values == values[0]):
        raise Unsupported("predictnl with a prediction constant over observations "
                          "(its warning has no open witness)")

    if (np.any(~np.isfinite(values) | (np.abs(values) > M.MAXDOUBLE))
            or np.any(~np.isfinite(variance) | (variance < 0))):
        raise Unsupported("predictnl contrast or variance outside the supported numeric range")

    typ = _storage_for_new(it, None, None, False)
    outputs = []
    for output_name, result in ((name, values), (se_name, np.sqrt(variance))):
        data = np.full(it.ds.N, M.SYSMISS)
        data[valid] = result
        data = store_values(typ, data)
        if M.is_missing(data[valid]).any():
            raise Unsupported(f"predictnl result outside the range of {typ} storage")
        label = UnwitnessedLabel("the variable label predictnl assigns (no published log shows it)")
        outputs.append(Variable(output_name, typ, data, label=label))

    for output in outputs:
        it.ds.add(output)
