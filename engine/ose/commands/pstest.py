"""Covariate balance before and after common-support matching."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import root
from scipy.special import log_ndtr, ndtri
from scipy.stats import chi2, f, t

from .. import ml
from ..errors import StataError, Unsupported
from ..fmt import gnum
from ..interp import command
from ..missing import is_missing
from ..syntax import parse_standard
from .estimation import ClearedResults


@dataclass(frozen=True)
class Sample:
    values: np.ndarray
    treated: np.ndarray
    weight: np.ndarray

    def moments(self, values):
        """Return treated and control means, variances and weight totals."""
        means, variances, masses = [], [], []
        for group in (self.treated, ~self.treated):
            x, w = values[group], self.weight[group]
            mass = w.sum()
            if len(w) < 2 or mass <= 1:
                raise Unsupported("pstest requires observations and weight mass in both groups")
            mean = (w / mass) @ x
            with np.errstate(over="ignore", invalid="ignore"):
                variance = (w / (mass - 1)) @ (x - mean) ** 2
            if not np.isfinite(mean) or not np.isfinite(variance):
                raise Unsupported("pstest group moments exceed the numeric range")
            means.append(mean)
            variances.append(variance)
            masses.append(mass)
        return np.array(means), np.array(variances), np.array(masses)

    def cutoffs(self):
        df = np.count_nonzero(self.treated) - 1
        return f.ppf([0.025, 0.975], df, df)


def _matched_samples(ds, covariates):
    if not all(ds.has(name) for name in ("_treated", "_support", "_weight")):
        raise Unsupported("pstest requires the matching variables _treated, _support and _weight")
    markers = [ds.var(name) for name in ("_treated", "_support", "_weight")]
    if any(var.isstr for var in [*markers, *covariates]):
        raise StataError("type mismatch", 109)
    values = np.column_stack([var.data for var in covariates])
    if is_missing(values).any() or not np.isfinite(values).all():
        raise Unsupported("pstest requires complete numeric covariates")
    treatment, support, weight = (var.data for var in markers)
    if (not np.isin(treatment, (0, 1)).all() or not np.isin(support, (0, 1)).all()
            or not np.isfinite(weight).all() or (weight < 0).any()):
        raise Unsupported("pstest requires valid treatment, support and weight markers")
    treated = treatment == 1
    active = (weight > 0) & ~is_missing(weight)
    matched_treated = treated & (support == 1)
    if ((active & (support != 1)).any() or (weight[matched_treated] != 1).any()
            or not np.isclose(weight[active & ~treated].sum(), matched_treated.sum(), rtol=1e-10, atol=1e-8)):
        raise Unsupported("pstest requires unit matched treated weights and matching control weight mass")
    return (Sample(values, treated, np.ones(ds.N)),
            Sample(values[active], treated[active], weight[active]))


def _probit(sample):
    """Return the probit likelihood statistics and fitted linear index."""
    columns = ml.independent_columns(sample.values)
    if not columns:
        raise Unsupported("pstest probit has no estimable covariates")
    x = sample.values[:, columns]
    x = (x - x.mean(axis=0)) / x.std(axis=0)
    design = np.column_stack([np.ones(len(x)), x])
    signed = design * np.where(sample.treated, 1, -1)[:, None]
    mass = sample.weight.sum()
    fraction = sample.weight[sample.treated].sum() / mass
    initial = np.zeros(design.shape[1])
    initial[0] = ndtri(fraction)

    def derivatives(beta, hessian=False):
        z = signed @ beta
        mills = np.exp(-0.5 * (z**2 + np.log(2 * np.pi)) - log_ndtr(z))
        slope = sample.weight * mills
        if hessian:
            return signed.T @ ((-slope * (z + mills))[:, None] * signed)
        return signed.T @ slope

    def hessian(beta):
        return derivatives(beta, hessian=True)

    try:
        # A Newton step supplies a useful scale when the null intercept is zero.
        start = initial - np.linalg.solve(hessian(initial), derivatives(initial))
    except np.linalg.LinAlgError as exc:
        raise Unsupported("pstest probit has singular information") from exc
    fit = root(derivatives, start, jac=hessian, tol=1e-11)
    index = design @ fit.x
    score = np.linalg.norm(derivatives(fit.x), ord=np.inf)
    # Extreme indices can give a near-zero score on separated data.
    if not np.all(np.abs(index) < 8) or not score <= 1e-8:
        raise Unsupported("pstest probit has no supported finite optimum")
    null_ll = sample.weight @ log_ndtr(signed @ initial)
    fitted_ll = sample.weight @ log_ndtr(signed @ fit.x)
    lr = 2 * (fitted_ll - null_ll)
    if not np.isfinite(lr) or lr <= 0:
        raise Unsupported("pstest probit has no estimable index variation")
    return (1 - fitted_ll / null_ll, lr, chi2.sf(lr, len(columns))), index


def _bias(means, variances):
    scale = np.sqrt(variances.mean())
    if not np.isfinite(scale) or scale == 0:
        raise Unsupported("pstest has an undefined standardized bias")
    return 100 * (means[0] - means[1]) / scale


def _ratio(variances):
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        ratio = variances[0] / variances[1]
    if not np.isfinite(ratio):
        raise Unsupported("pstest has an undefined variance ratio")
    return ratio


def _outside(value, lower, upper):
    return not lower <= value <= upper


def _mean_text(value):
    if abs(value) >= 1e6:
        return f"{value:.1e}"
    return gnum(value, 7)


def _covariate_row(moments, width, label, tag, bias, reduction, binary, cutoffs):
    means, variances, masses = moments
    df = masses.sum() - 2
    pooled = ((masses - 1) @ variances) / df
    if not np.isfinite(pooled) or pooled <= 0:
        raise Unsupported("pstest has an undefined treatment t-test")
    statistic = (means[0] - means[1]) / np.sqrt(pooled * (1 / masses).sum())
    pvalue = 2 * t.sf(abs(statistic), df)
    ratio = None if binary else _ratio(variances)
    flag = ratio is not None and _outside(ratio, *cutoffs)
    ratio_text = "." if ratio is None else f"{ratio:.2f}"
    treated, control = map(_mean_text, means)
    row = (f"{label:<{width}} {tag}  | {treated:>6}   {control:>6}  {bias:7.1f}{reduction:>8} "
           f"|{statistic:7.2f}  {pvalue:05.3f} |{ratio_text:>6}{'*' if flag else ''}")
    return row, flag


def _summary_row(label, sample, biases, flags, nonbinary):
    (pseudo_r2, lr, pvalue), index = _probit(sample)
    means, variances, _ = sample.moments(index)
    b, r = _bias(means, variances), _ratio(variances)
    b_text = f"{b:6.1f}" + ("*" if b >= 25 else "")
    r_text = f"{r:5.2f}" + ("*" if _outside(r, 0.5, 2) else "")
    # Absolute bias is stored as float before computing the summary.
    stored = np.asarray(biases, dtype=np.float32).astype(float)
    percent = 100 * flags / nonbinary
    return (f" {label:<10}|{pseudo_r2:6.3f} {lr:9.2f} {pvalue:8.3f}   "
            f"{stored.mean():6.1f}    {np.median(stored):6.1f}    {b_text:<9}"
            f"{r_text:<9}{percent:3.0f}")


def _display(covariates, unmatched, matched):
    binary = np.isin(unmatched.values, (0, 1)).all(axis=0)
    nonbinary = np.count_nonzero(~binary)
    if not nonbinary:
        raise Unsupported("pstest %Var needs a nonbinary covariate denominator")
    # The witness prints width 22 and its longest label is 22 characters, so
    # it does not settle whether the column follows the names (at least 22)
    # or the longest label. Refuse wherever those two rules disagree.
    width = max(22, *(len(var.name) for var in covariates))
    if max(len(var.label or var.name) for var in covariates) != width:
        raise Unsupported("pstest label column width: no open log settles it unless the longest label "
                          "is as wide as the longest name, with at least 22 characters")
    border = "-" * (width + 66)
    lines = [
        "", border,
        " " * (width - 6) + "Unmatched |       Mean               %reduct |     t-test    |  V(T)/",
        f"{'Variable':<{width - 4}}Matched | Treated Control    %bias  |bias| |    t    p>|t| |  V(C)",
        "+".join("-" * n for n in (width + 4, 34, 15, 10)),
    ]
    before_cutoffs, after_cutoffs = unmatched.cutoffs(), matched.cutoffs()
    before_biases, after_biases = [], []
    before_flags = after_flags = 0
    for i, var in enumerate(covariates):
        before = unmatched.moments(unmatched.values[:, i])
        after = matched.moments(matched.values[:, i])
        before_bias, after_bias = _bias(before[0], before[1]), _bias(after[0], before[1])
        reduction = f"{100 * (1 - abs(after_bias / before_bias)):.1f}" if before_bias else "."
        label = var.label or var.name
        urow, uflag = _covariate_row(before, width, label, "U", before_bias, "", binary[i], before_cutoffs)
        mrow, mflag = _covariate_row(after, width, "", "M", after_bias, reduction, binary[i], after_cutoffs)
        lines.extend([urow, mrow, " " * (width + 4) + "|" + " " * 34 + "|" + " " * 15 + "|"])
        before_biases.append(abs(before_bias))
        after_biases.append(abs(after_bias))
        before_flags += uflag
        after_flags += mflag

    ul, uh = before_cutoffs
    mlower, mh = after_cutoffs
    lines.extend([
        border,
        f"* if variance ratio outside [{ul:.2f}; {uh:.2f}] for U and [{mlower:.2f}; {mh:.2f}] for M",
        "", "-" * 83,
        " Sample    | Ps R2   LR chi2   p>chi2   MeanBias   MedBias      B      R     %Var",
        "-" * 11 + "+" + "-" * 71,
        _summary_row("Unmatched", unmatched, before_biases, before_flags, nonbinary),
        _summary_row("Matched", matched, after_biases, after_flags, nonbinary),
        "-" * 83,
        "* if B>25%, R outside [0.5; 2]",
    ])
    return lines


@command("pstest", 6)
def cmd_pstest(it, rest):
    p = parse_standard(rest)
    tokens = p.varlist.split()
    if (p.options != {"both": True, "label": True} or p.weight or p.if_ or p.in_ or p.using or p.exp
            or it.by is not None or not tokens or not all(token.isidentifier() for token in tokens)):
        raise Unsupported("pstest requires plain covariates and the both label options")
    covariates = [it.ds.find(token) for token in tokens]
    reserved = {"_treated", "_support", "_weight"}
    names = {var.name for var in covariates}
    if len(names) != len(covariates) or names & reserved:
        raise Unsupported("pstest requires distinct covariates outside the matching markers")
    unmatched, matched = _matched_samples(it.ds, covariates)
    for line in _display(covariates, unmatched, matched):
        it.print_wrapped(line)
    # The original refits probits and stores its own results; no open log
    # reads e() or r() after it, so both refuse until a command sets them.
    it.e = ClearedResults("e()", after="pstest")
    it.r = ClearedResults("r()", after="pstest")
