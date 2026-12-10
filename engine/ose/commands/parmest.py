"""Build a parameter dataset from the current single-equation fit."""
import re

import numpy as np
from scipy import stats

from .. import missing as M
from ..dataset import Dataset, Variable
from ..errors import StataError, Unsupported
from ..interp import command
from ..syntax import parse_options, split_top


@command("parmest")
def cmd_parmest(it, rest):
    args, options = split_top(rest)
    opts = parse_options(options or "")
    if args.strip() or set(opts) != {"level", "norestore"} or opts["norestore"] is not True:
        raise Unsupported("parmest requires level() and bare norestore")
    level_args = str(opts["level"]).split()
    if not level_args or any(not re.fullmatch(r"0|[1-9][0-9]?", arg) for arg in level_args):
        raise Unsupported("parmest level() requires integer percentages from 0 to 99")
    levels = sorted(map(int, level_args))
    if len(set(levels)) != len(levels):
        raise StataError("repeated confidence level", 198)

    fit = it.e
    if not fit:
        raise StataError("last estimation results not found", 301)
    if not {"_fullnames", "_colnames", "_b", "V", "df_r"} <= fit.keys():
        raise Unsupported("parmest requires full coefficient names, covariance and residual degrees of freedom")
    fullnames = fit["_fullnames"]
    fitted_names = fit["_colnames"]
    if not fullnames:
        raise Unsupported("parmest with no coefficients")
    names = [*fullnames, *fitted_names]
    if "_eqnames" in fit or any(":" in name for name in names):
        raise Unsupported("parmest with equation-qualified coefficients")
    if any(re.search(r"(?:^|#)[0-9]*o\.", name) for name in names):
        raise Unsupported("parmest with omitted coefficients")

    df = fit["df_r"]
    if not 0 < df <= M.MAXDOUBLE:
        raise Unsupported("parmest needs positive residual degrees of freedom")
    fitted = dict(zip(fitted_names, zip(fit["_b"], np.diag(fit["V"]))))
    if any(variance == 0 and estimate == 0 for estimate, variance in fitted.values()):
        # Some fits store an omitted coefficient as a zero without marking its name.
        raise Unsupported("parmest cannot distinguish zero fitted coefficients with zero variance from omissions")
    parameters, estimates, standard_errors = [], [], []
    for name in fullnames:
        if name in fitted:
            estimate, variance = fitted[name]
            if not 0 <= variance <= M.MAXDOUBLE or not abs(estimate) <= M.MAXDOUBLE:
                raise Unsupported("parmest with invalid coefficient estimates or variances")
        else:
            base = re.fullmatch(r"([0-9]+)\.(\w+)", name)
            if base is None:
                raise Unsupported("parmest with an unrecognised base coefficient")
            name = f"{base[1]}b.{base[2]}"
            estimate, variance = 0.0, 0.0
        parameters.append(name)
        estimates.append(estimate)
        standard_errors.append(np.sqrt(variance))

    estimate = np.asarray(estimates)
    stderr = np.asarray(standard_errors)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        t = np.divide(estimate, stderr, where=stderr > 0, out=np.full(len(parameters), np.nan))
        columns = {"estimate": estimate, "stderr": stderr, "dof": np.full(len(parameters), df),
                   "t": t, "p": 2 * stats.t.sf(np.abs(t), df)}
        for level in levels:
            half_width = stats.t.isf((100 - level) / 200, df) * stderr
            columns[f"min{level}"] = estimate - half_width
            columns[f"max{level}"] = estimate + half_width
    width = max(len(name.encode("utf-8", "surrogateescape")) for name in parameters)
    variables = [Variable("parm", f"str{width}", np.asarray(parameters, dtype=object))]
    variables.extend(Variable(name, "double", M.clean(values)) for name, values in columns.items())
    dataset = Dataset(variables)
    dataset.varabbrev = it.ds.varabbrev
    dataset.changed = True
    it.ds = dataset
