"""predict after regress (xb, residuals, leverage), logit (pr, xb) and xtpcse (xb).

Every number printed here is recorded in docs/estimators/predict-test.md with its formula, source and the
independent check. The layout comes from open-list logs: UYWSDC (`predict ..., residuals` after `reg`, then the
`(N missing values generated)` note) and G1UYL0 (`predict` with no option after `logit`: the `(option pr assumed;
Pr(depvar))` note, then the missing-value count); the default-statistic note after regress, `(option xb assumed;
fitted values)`, is the one the census logs print (see the doc).

New values are computed for every row whose regressors are all non-missing, inside the estimation sample or not
(`if` and `in` limit them), then stored in the session's default type (float) unless a type is named. Anything not
listed here (stdp, cooksd, score, ...; a fit with weights; regressors replaced or time-series operators
since the fit; a factor level the fit never saw) raises Unsupported instead of printing a guessed line.
"""
import re

import numpy as np
from scipy.special import expit

from .. import missing as M
from ..dataset import NUMERIC, UnwitnessedLabel, Variable
from ..errors import StataError, Unsupported
from ..interp import command
from ..syntax import opt_lookup, parse_standard
from .data import _storage_for_new, plural, row_mask, store_values
from .margins_predictions import _design

NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,31}$")


def fit_design(it, fit):
    """The design the fit used, rebuilt on every row of the data in memory.

    Returns (X with a constant last, complete) where complete marks the rows whose regressors are all non-missing.
    The fit-time columns (their levels) are kept; the check that they still reproduce the estimation-sample design
    is the one margins makes."""
    sample = fit.get("_sample")
    if (sample is None or fit.get("_sample_ds") is not it.ds
            or fit.get("_sample_epoch") != it.ds.row_epoch or len(sample) != it.ds.N):
        raise Unsupported("predict requires the original estimation sample (rows changed since the fit)")
    cols = fit["_cols"]
    comps = {comp.key(): comp for col in cols for comp in col.term.comps}
    if any(comp.time is not None for comp in comps.values()):
        raise Unsupported("predict after a fit with time-series operators")
    n = it.ds.N
    fit_rows = fit.get("_design_rows")
    if fit_rows is None:
        fit_rows = np.flatnonzero(sample)
    everything = np.arange(n)
    try:
        now = {key: comp.data(it.ds, everything) for key, comp in comps.items()}
    except StataError as exc:
        raise Unsupported(f"predict after the model regressors changed ({exc.msg})") from exc
    if any(v.dtype.kind not in "fiu" for v in now.values()):
        raise Unsupported("predict with nonnumeric model regressors")
    # The values the fit saw must still be what is in memory for the fit rows.
    original = _design(cols, {key: v[fit_rows] for key, v in now.items()}, {}, {}, len(fit_rows))
    if any(not np.array_equal(original[:, j], col.data) for j, col in enumerate(cols)):
        raise Unsupported("predict after the model regressors changed since the fit")
    complete = np.ones(n, dtype=bool)
    for v in now.values():
        complete &= v < M.SYSMISS
    # A factor level the fit never saw: Stata's treatment is not pinned by a log.
    for key, v in now.items():
        if key[1]:
            seen = np.unique(v[fit_rows])
            if complete.any() and not np.isin(v[complete], seen).all():
                raise Unsupported("predict at a factor level absent from the estimation sample")
    X = _design(cols, {key: np.where(complete, v, 0.0) for key, v in now.items()}, {}, {}, n)
    return X, complete


@command("predict")      # no census log abbreviates it (0 of 158 logs); an abbreviation is unknown
def cmd_predict(it, rest):
    try:
        p = parse_standard(rest, using=False)
    except StataError as exc:
        raise Unsupported(f"predict syntax ({exc.msg})") from exc
    if p.weight or p.using or p.exp is not None:
        raise Unsupported("predict with weights, using or an expression")
    fit = it.e
    if not fit:
        raise StataError("last estimates not found", 301)
    kind = fit.get("cmd")
    if kind not in ("regress", "logit", "xtpcse") or "_b" not in fit:
        raise Unsupported(f"predict after {kind} (only after regress and logit or an xtpcse fit)")
    if fit.get("wtype"):
        raise Unsupported(f"predict after a weighted fit ({fit['wtype']})")
    head = p.varlist.split()
    if len(head) == 2:
        typ, name = head
        if typ not in NUMERIC:
            raise Unsupported(f"predict with storage type {typ}")
    elif len(head) == 1:
        typ, name = None, head[0]
    else:
        raise StataError("invalid syntax", 198)
    if not NAME.match(name):
        raise StataError(f"{name} invalid name", 198)
    allowed = {"regress": "XB Residuals LEVerage HAT", "logit": "XB PR", "xtpcse": "XB"}[kind]
    try:
        o = opt_lookup(p.options, allowed)
    except StataError as exc:
        raise Unsupported(f"predict option ({exc.msg}); after {kind} supported statistics are "
                          + ", ".join(allowed.lower().split())) from exc
    if any(v is not True for v in o.values()):
        raise Unsupported("predict statistic with an argument")
    if len(o) > 1:
        raise Unsupported("predict with more than one statistic")
    stat = next(iter(o), "pr" if kind == "logit" else "xb")
    if it.ds.has(name):
        raise StataError(f"variable {name} already defined", 110)

    depvar = it.ds.var(fit["depvar"]) if stat == "residuals" else None
    if depvar is not None and (depvar.isstr or not it.ds.has(fit["depvar"])):
        raise Unsupported("predict, residuals without the numeric dependent variable in memory")
    X, complete = fit_design(it, fit)
    b = np.asarray(fit["_b"], dtype=np.float64)
    if len(b) != X.shape[1]:
        raise Unsupported("predict with a coefficient vector that does not match the model columns")
    selected = row_mask(it, p)
    null = fit.get("_null")
    if null is not None and null.shape[1]:
        outside = X[complete & selected & ~fit["_sample"]]
        error = np.linalg.norm(outside @ null, axis=1)
        limit = max(X.shape) * np.finfo(X.dtype).eps * np.linalg.norm(outside, axis=1)
        if np.any(error > limit):
            raise Unsupported("prediction depends on which collinear term is omitted")
    with np.errstate(over="ignore", invalid="ignore"):
        eta = X @ b
        if stat in ("leverage", "hat"):
            if fit.get("vce") != "ols":
                raise Unsupported("predict, leverage requires regress with OLS covariance")
            kept = [j for j, col in enumerate(fit["_cols"]) if not col.omitted] + [len(fit["_cols"])]
            design = X[:, kept]
            r = np.linalg.qr(design[fit["_sample"]], mode="r")
            values = np.square(np.linalg.solve(r.T, design.T)).sum(axis=0)
        elif stat == "residuals":
            y = depvar.data.astype(np.float64)
            complete = complete & (y < M.SYSMISS)
            values = y - eta
        elif stat == "pr":
            values = expit(eta)
        else:
            values = eta
    complete = complete & np.isfinite(values)
    data = np.where(complete & selected, values, M.SYSMISS)
    typ = _storage_for_new(it, typ, None, False)
    data = store_values(typ, data)
    if typ in ("byte", "int", "long"):
        raise Unsupported(f"predict into storage type {typ}")
    var = Variable(name, typ, data)
    if stat == "xb":
        var.label = "Linear prediction"
    elif stat == "pr":
        var.label = f"Pr({fit['depvar']})"
    else:
        label = "residuals" if stat == "residuals" else "leverage"
        var.label = UnwitnessedLabel(f"the variable label predict gives {label} (no published log shows it)")
    if not o:
        if kind == "logit":
            it.print(f"(option pr assumed; Pr({fit['depvar']}))")
        else:
            it.print("(option xb assumed; fitted values)")
    it.ds.add(var)
    missing = int((data >= M.SYSMISS).sum())
    if missing:
        it.print(f"({plural(missing, 'missing value', 'missing values')} generated)")
