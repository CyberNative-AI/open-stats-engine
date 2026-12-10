"""Conditional binary logit with a fixed total of positives in each stratum."""
import re

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.stats import chi2, norm

from .. import fvars as FV
from .. import ml
from ..errors import StataError, Unsupported
from ..fmt import gnum
from ..interp import command
from ..syntax import parse_standard
from ..table import display_rows, name_width, print_table
from .data import row_mask
from .logit import iteration_line, newton


NAME = r"[A-Za-z_]\w*"
CLOGIT_DIGITS = "clogit digits not settled by the shared iteration rule"


def _stratum_moments(beta, x, y, events):
    """Log denominator, mean and covariance of subset sums relative to the observed sum.

    Each state counts subsets of a given size among the rows seen so far.
    Adding a row mixes the states that skip it and that include it. Keeping
    the conditional covariance directly avoids subtracting two second moments.
    """
    k = x.shape[1]
    mass = np.zeros(events + 1)
    mean = np.zeros((events + 1, k))
    cov = np.zeros((events + 1, k, k))
    for i, (row, event, eta) in enumerate(zip(x, y, x @ beta)):
        # Express both transitions relative to the observed response of this row.
        skip_log, take_log = (-eta, 0.0) if event else (0.0, eta)
        skip_row, take_row = (-row, 0.0) if event else (0.0, row)
        if i < events:
            mass[i + 1] = mass[i] + take_log
            mean[i + 1] = mean[i] + take_row
            cov[i + 1] = cov[i]
        n = min(i, events)
        if n:
            skip = mass[1:n + 1] + skip_log
            take = mass[:n] + take_log
            total = np.logaddexp(skip, take)
            a, b = np.exp(skip - total), np.exp(take - total)
            skip_mean, take_mean = mean[1:n + 1] + skip_row, mean[:n] + take_row
            delta = take_mean - skip_mean
            mean[1:n + 1] = a[:, None] * skip_mean + b[:, None] * take_mean
            cov[1:n + 1] = (a[:, None, None] * cov[1:n + 1] + b[:, None, None] * cov[:n]
                            + (a * b)[:, None, None] * delta[:, :, None] * delta[:, None, :])
            mass[1:n + 1] = total
        mass[0] += skip_log
        mean[0] += skip_row
    return mass[events], mean[events], cov[events]


def _conditional_problem(x, y, groups):
    """Prepare the sample and likelihood shared by both conditional estimators."""
    if not np.all((y == 0) | (y == 1)):
        raise Unsupported("conditional logit requires a binary 0/1 outcome")
    order = np.argsort(groups, kind="stable")
    splits = np.flatnonzero(groups[order][1:] != groups[order][:-1]) + 1
    keep = np.zeros(len(y), dtype=bool)
    strata = []
    multiple = False
    for rows in np.split(order, splits):
        outcome = y[rows].astype(bool)
        events = int(outcome.sum())
        if events == 0 or events == len(rows):
            continue
        keep[rows] = True
        multiple |= events > 1
        design = x[rows] - x[rows[0]]
        # Conditioning makes common within-stratum offsets cancel. When
        # controls are fewer, sum their negated covariates instead.
        if events > len(rows) - events:
            design, outcome, events = -design, ~outcome, len(rows) - events
        strata.append((design, outcome, events))
    if not strata:
        raise StataError("no observations", 2000)
    stacked = np.vstack([design for design, _, _ in strata])
    scale = np.max(np.abs(stacked), axis=0)
    if not np.all(np.isfinite(scale)) or np.any(scale == 0) or np.linalg.matrix_rank(stacked / scale) < x.shape[1]:
        raise Unsupported("conditional logit requires a full-rank within-group design")
    strata = [(design / scale, outcome, events) for design, outcome, events in strata]
    k = x.shape[1]

    def evaluate(beta):
        ll = 0.0
        score = np.zeros(k)
        information = np.zeros((k, k))
        for design, outcome, events in strata:
            mass, mean, covariance = _stratum_moments(beta, design, outcome, events)
            ll -= mass
            score -= mean
            information += covariance
        return ll, score, information

    dropped = len(splits) + 1 - len(strata)
    return evaluate, scale, keep, len(strata), dropped, multiple


def _unscale_fit(beta, factor, scale):
    inverse = cho_solve(factor, np.eye(len(beta)))
    coefficients = beta / scale
    covariance = (inverse / scale[:, None]) / scale
    if not (np.all(np.isfinite(coefficients)) and np.all(np.isfinite(covariance))
            and np.all(np.diag(covariance) > 0)):
        raise Unsupported("conditional logit covariance outside the numeric range")
    return coefficients, covariance


def fit_conditional_logit(x, y, groups):
    """Fit a complete-case binary sample and return a mask within those rows."""
    evaluate, scale, keep, n_groups, _, _ = _conditional_problem(x, y, groups)
    beta = np.zeros_like(scale)
    ll, score, information = evaluate(beta)
    delta_ll = np.inf
    for _ in range(50):
        try:
            factor = cho_factor(information)
            step = cho_solve(factor, score)
        except (ValueError, np.linalg.LinAlgError) as exc:
            raise Unsupported("conditional logit information is singular or nonfinite") from exc
        # A small likelihood gain alone can also occur under separation.
        if abs(delta_ll) < 1e-10 and np.max(np.abs(step)) < 1e-8:
            coefficients, covariance = _unscale_fit(beta, factor, scale)
            return coefficients, covariance, ll, keep, n_groups
        tolerance = 4 * np.spacing(abs(ll))
        for _ in range(32):
            trial = beta + step
            next_ll, next_score, next_information = evaluate(trial)
            if np.isfinite(next_ll) and next_ll >= ll - tolerance:
                beta, delta_ll = trial, next_ll - ll
                ll, score, information = next_ll, next_score, next_information
                break
            step *= 0.5
        else:
            break
    raise Unsupported("conditional logit did not converge to a finite solution")


@command("xtlogit", 7)
def cmd_xtlogit(it, rest):
    parsed = parse_standard(rest, using=False)
    words = parsed.varlist.split()
    if (parsed.options != {"fe": True} or parsed.weight or parsed.exp is not None or len(words) < 2
            or any(not re.fullmatch(NAME, word, re.ASCII) for word in words)):
        raise Unsupported("xtlogit requires fe and an unweighted numeric outcome and regressors")
    if not it.quiet:
        raise Unsupported("xtlogit, fe output has no open log witness")
    ds = it.ds
    declaration = ds.time_declaration
    if declaration is None or declaration.panel is None:
        raise StataError("panel variable not set", 111)
    panel = declaration.panel
    outcome, *regressors = [ds.find(word) for word in words]
    if any(var.isstr for var in [panel, outcome, *regressors]):
        raise StataError("type mismatch", 109)
    names = [var.name for var in regressors]
    eligible = FV.complete_cases(ds, [panel.name, outcome.name, *names], row_mask(it, parsed))
    x = np.column_stack([var.data[eligible] for var in regressors])
    b, v, ll, keep, groups = fit_conditional_logit(x, outcome.data[eligible], panel.data[eligible])
    eligible[np.flatnonzero(eligible)] = keep
    it.e = {"cmd": "xtlogit", "model": "fe", "depvar": outcome.name, "N": float(keep.sum()),
            "N_g": float(groups), "ll": ll, "rank": float(len(names)),
            "_b": b, "V": v, "_colnames": names, "_sample": eligible,
            "_sample_epoch": ds.row_epoch, "_sample_ds": ds}
    it.r = {}


def _clogit_last_iterate(evaluate, scale, x, y):
    # The published traces start at the pooled logit slopes on the retained
    # sample. The intercept is only used in that preliminary fit.
    pooled = np.column_stack((x, np.ones(len(y))))
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            start, _, _, converged = newton(pooled, y)
            if not converged:
                raise Unsupported(CLOGIT_DIGITS)
            beta = start[:-1] * scale
            ll, score, information = evaluate(beta)
            trace = [ll]
            factor = cho_factor(information)
            for _ in range(50):
                direction = cho_solve(factor, score)

                def trial(step):
                    value, gradient, info = evaluate(beta + step * direction)
                    if not np.isfinite(value):
                        raise Unsupported(CLOGIT_DIGITS)
                    return value, (gradient, info)

                step, (next_ll, (score, information)) = ml.step(trial, ll)
                if next_ll < ll:
                    raise Unsupported(CLOGIT_DIGITS)
                beta = beta + step * direction
                trace.append(next_ll)
                factor = cho_factor(information)
                if ml.converged(ll, next_ll, ml.nr_measure(score, information)):
                    b, covariance = _unscale_fit(beta, factor, scale)
                    return b, covariance, trace
                ll = next_ll
    except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
        raise Unsupported(CLOGIT_DIGITS) from exc
    raise Unsupported(CLOGIT_DIGITS)


def _print_clogit(it, fit, cols, trace, dropped, dropped_rows, multiple):
    depvar, b = fit["depvar"], fit["_b"]
    se = np.sqrt(np.diag(fit["V"]))
    z = b / se
    bound = norm.ppf(0.975) * se
    stats = np.column_stack((b, se, z, 2 * norm.sf(abs(z)), b - bound, b + bound))
    if not np.all(np.isfinite(stats)):
        raise Unsupported(CLOGIT_DIGITS)
    iterations = [iteration_line(i, "likelihood", value) for i, value in enumerate(trace)]
    width = name_width(it, cols, depvar=depvar, legacy=True)
    display_rows(it, cols, namew=width, legacy=True)

    if multiple:
        it.print("note: multiple positive outcomes within groups encountered.")
    if dropped:
        label = "group" if dropped == 1 else "groups"
        it.print(f"note: {dropped:,} {label} ({dropped_rows:,} obs) dropped because of all positive or")
        it.print("      all negative outcomes.")
    it.print("")
    for line in iterations:
        it.print(line)
    it.print("")
    it.print("Conditional (fixed-effects) logistic regression")
    it.print("")
    for left, label, value in (
        ("", "Number of obs", f"{int(fit['N']):,}"),
        ("", f"LR chi2({len(b)})", f"{fit['chi2']:.2f}"),
        ("", "Prob > chi2", f"{fit['p']:.4f}"),
        (f"Log likelihood = {gnum(fit['ll'], 10)}", "Pseudo R2", f"{fit['r2_p']:.4f}"),
    ):
        it.print(f"{left:<48}{label:<17} = {value:>10}")
    it.print("")
    print_table(it, depvar, cols, stats, None, None, stat="z", legacy=True, namew=width)


@command("clogit")
def cmd_clogit(it, rest):
    parsed = parse_standard(rest, using=False)
    words = parsed.varlist.split()
    group_opt = re.fullmatch(r"\s*group\(\s*(" + NAME + r")\s*\)\s*", parsed.opt_text, re.ASCII)
    if (group_opt is None or parsed.weight or parsed.exp is not None
            or len(words) < 2 or not re.fullmatch(NAME, words[0], re.ASCII)
            or any(not re.fullmatch(r"(?:i\.)?" + NAME, word, re.ASCII) for word in words[1:])
            or sum(word.startswith("i.") for word in words[1:]) > 1):
        raise Unsupported("clogit requires group() and unweighted plain regressors or one i. factor")
    if it.quiet:
        raise Unsupported("quietly clogit has no open log witness")

    ds = it.ds
    outcome, panel = ds.find(words[0]), ds.find(group_opt[1])
    if outcome.isstr or panel.isstr:
        raise StataError("type mismatch", 109)
    terms = FV.parse(ds, " ".join(words[1:]))
    sample = FV.complete_cases(ds, [outcome.name, panel.name, *FV.variables(terms)], row_mask(it, parsed))
    rows = np.flatnonzero(sample)
    if not len(rows):
        raise StataError("no observations", 2000)
    cols = FV.design(ds, terms, rows)
    x = np.column_stack([col.data for col in cols])
    y = outcome.data[rows]
    try:
        evaluate, scale, keep, n_groups, dropped, multiple = _conditional_problem(x, y, panel.data[rows])
    except StataError as exc:
        # Every group was dropped for a constant outcome. No open log shows
        # what the printed command says then, so refuse rather than guess.
        if exc.rc == 2000:
            raise Unsupported("clogit with every group dropped has no open log witness") from exc
        raise
    b, covariance, trace = _clogit_last_iterate(evaluate, scale, x[keep], y[keep])
    ll0, _, _ = evaluate(np.zeros_like(scale))
    n = int(keep.sum())
    ll = trace[-1]
    if not (np.isfinite(ll0) and ll0 <= ll < 0):
        raise Unsupported(CLOGIT_DIGITS)
    lr = 2 * (ll - ll0)
    sample[rows] = keep
    fit = {"cmd": "clogit", "depvar": outcome.name, "N": float(n), "N_g": float(n_groups),
           "ll": ll, "ll_0": ll0, "rank": float(len(b)), "ic": float(len(trace) - 1),
           "chi2": lr, "p": float(chi2.sf(lr, len(b))), "r2_p": 1 - ll / ll0,
           "_b": b, "V": covariance, "_colnames": [col.name for col in cols],
           "_sample": sample, "_sample_epoch": ds.row_epoch, "_sample_ds": ds}
    _print_clogit(it, fit, cols, trace, dropped, len(keep) - n, multiple)
    it.e = fit
    it.r = {}
