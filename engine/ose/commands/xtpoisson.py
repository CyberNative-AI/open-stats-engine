"""Conditional fixed-effects Poisson with panel-clustered standard errors."""
import numpy as np
from scipy.special import gammaln
from scipy.stats import chi2, norm

from .. import fvars as FV
from .. import ml
from ..errors import StataError, Unsupported
from ..fmt import gnum
from ..interp import command
from ..syntax import opt_lookup, parse_standard
from ..table import NUMW, _legacy_coef_number, display_rows, name_width, print_table
from .data import row_mask

MAXITER = 100


def _fit(x, y, starts, codes, totals):
    """Newton fit with the shared step and convergence rules."""
    constant = gammaln(totals + 1).sum() - gammaln(y + 1).sum()
    xy = x.T @ y

    def objective(b):
        eta = x @ b
        max_eta = np.maximum.reduceat(eta, starts)
        exp_eta = np.exp(eta - max_eta[codes])
        exp_sum = np.add.reduceat(exp_eta, starts)
        ll = constant + y @ eta - totals @ (max_eta + np.log(exp_sum))
        if not np.isfinite(ll):
            raise Unsupported("xtpoisson likelihood outside the numeric range")
        return ll, exp_eta * (totals / exp_sum)[codes]

    def derivatives(mu):
        means = np.add.reduceat(x * mu[:, None], starts, axis=0) / totals[:, None]
        centered = x - means[codes]
        return xy - x.T @ mu, (centered * mu[:, None]).T @ centered

    b = np.zeros(x.shape[1])
    ll, mu = objective(b)
    score, information = derivatives(mu)
    trace = [ll]
    for _ in range(MAXITER):
        direction = np.linalg.solve(information, score)
        step, (new_ll, mu) = ml.step(lambda t: objective(b + t * direction), ll)
        b = b + step * direction
        score, information = derivatives(mu)
        trace.append(new_ll)
        if ml.converged(ll, new_ll, ml.nr_measure(score, information)):
            scores = np.add.reduceat((y - mu)[:, None] * x, starts, axis=0)
            return b, np.linalg.solve(information, scores.T), trace
        ll = new_ll
    raise Unsupported("xtpoisson fit did not converge")


def _wald(b, covariance):
    singular = np.linalg.svd(covariance, compute_uv=False)
    tol = np.finfo(float).eps * len(b) * singular[0]
    rank = int(np.count_nonzero(singular > tol))
    support = np.flatnonzero(np.diag(covariance) > tol)
    if rank == 0 or len(support) != rank:
        raise Unsupported("xtpoisson Wald test with an unwitnessed covariance rank")
    restricted = covariance[np.ix_(support, support)]
    stat = float(b[support] @ np.linalg.solve(restricted, b[support]))
    if not np.isfinite(stat) or stat < 0:
        raise Unsupported("xtpoisson Wald statistic outside the numeric range")
    return rank, stat


def _print_model(it, panel, counts, trace, rank, stat):
    for j, ll in enumerate(trace):
        it.print(f"{f'Iteration {j}:':<14}Log pseudolikelihood = {gnum(ll, 10):>10}  ")
    it.print("")
    stat_text = f"{stat:.2f}"
    n = int(counts.sum())
    groups = len(counts)
    obs_count, group_count = f"{n:,}", f"{groups:,}"
    width = max(6, len(stat_text), len(obs_count), len(group_count))
    left = 59 - width

    def header(text, label, value):
        it.print(f"{text:<{left}}{label:<16} = {value:>{width}}")

    header("Conditional fixed-effects Poisson regression", "Number of obs", obs_count)
    header(f"Group variable: {panel}", "Number of groups", group_count)
    it.print("")
    it.print(f"{'':<{left}}Obs per group:")
    header("", "             min", str(counts.min()))
    header("", "             avg", f"{n / groups:.1f}")
    header("", "             max", str(counts.max()))
    it.print("")
    header("", f"Wald chi2({rank})", stat_text)
    header(f"Log pseudolikelihood = {gnum(trace[-1], 10)}", "Prob > chi2",
           f"{chi2.sf(stat, rank):.4f}")
    it.print("")


def _print_cut(it, counts, reason):
    groups = len(counts)
    if groups:
        label = "group" if groups == 1 else "groups"
        it.print(f"note: {groups} {label} ({counts.sum()} obs) dropped because of {reason}")


@command("xtpoisson")
def cmd_xtpoisson(it, rest):
    try:
        parsed = parse_standard(rest, using=False)
        opts = opt_lookup(parsed.options, "FE VCE()")
    except StataError as exc:
        raise Unsupported(f"xtpoisson syntax ({exc.msg})") from exc
    vce = opts.get("vce")
    if (set(opts) != {"fe", "vce"} or opts["fe"] is not True or not isinstance(vce, str)
            or vce.strip().lower() != "robust" or parsed.weight or parsed.exp is not None):
        raise Unsupported("xtpoisson requires fe vce(robust) and an unweighted varlist")

    ds = it.ds
    declaration = ds.time_declaration
    if declaration is None or declaration.panel is None:
        raise StataError("panel variable not set", 111)
    panel = declaration.panel.name
    varlist = parsed.varlist.split()
    if len(varlist) < 2:
        raise Unsupported("xtpoisson requires an outcome and regressors")
    outcome = ds.find(varlist[0])
    if outcome.isstr:
        raise StataError("type mismatch", 109)
    terms = FV.parse(ds, " ".join(varlist[1:]))
    if any(c.time and c.time[0] != "L" for term in terms for c in term.comps):
        raise Unsupported("xtpoisson time-series operators other than lags")
    mask = FV.complete_cases(ds, [outcome.name, panel] + FV.variables(terms), row_mask(it, parsed))
    rows = np.flatnonzero(mask)
    rows = rows[np.argsort(ds.var(panel).data[rows], kind="stable")]
    y = outcome.data[rows].astype(float)
    if not np.all((y >= 0) & (y <= 2**53) & (y == np.floor(y))):
        raise Unsupported("xtpoisson outcome outside the range of exact nonnegative counts")
    _, codes, counts = np.unique(ds.var(panel).data[rows], return_inverse=True, return_counts=True)
    totals = np.bincount(codes, weights=y)
    singletons = counts == 1
    all_zero = (totals == 0) & ~singletons
    keep = ~(singletons | all_zero)[codes]
    mask[rows[~keep]] = False
    rows, y = rows[keep], y[keep]
    group_sizes = counts[~(singletons | all_zero)]
    if not len(group_sizes):
        raise StataError("no observations", 2000)
    if len(group_sizes) < 2:
        raise Unsupported("xtpoisson requires at least two retained panels for panel-clustered inference")
    codes = np.repeat(np.arange(len(group_sizes)), group_sizes)
    starts = np.r_[0, np.cumsum(group_sizes[:-1])]
    totals = np.add.reduceat(y, starts)
    if np.any(totals > 2**53):
        raise Unsupported("xtpoisson panel totals outside the range of exact counts")

    columns = FV.design(ds, terms, rows)
    if not columns:
        raise Unsupported("xtpoisson has no estimable regressors")
    x = np.column_stack([col.data for col in columns])
    x = x - x[starts[codes]]
    varies = np.any(x != 0, axis=0)
    omitted = [col for col, keep in zip(columns, varies) if not keep]
    columns = [col for col, keep in zip(columns, varies) if keep]
    if not columns:
        raise Unsupported("xtpoisson has no regressors that vary within panels")
    x = x[:, varies]
    scale = np.max(np.abs(x), axis=0)
    x /= scale
    try:
        if np.linalg.matrix_rank(x) < x.shape[1]:
            raise Unsupported("xtpoisson regressors collinear with each other")
        b, influences, trace = _fit(x, y, starts, codes, totals)
        b /= scale
        influences /= scale[:, None]
        covariance = influences @ influences.T
        se = np.sqrt(np.diag(covariance))
        if not np.all(np.isfinite(b)) or not np.all(np.isfinite(se) & (se > 0)):
            raise Unsupported("xtpoisson coefficient or standard error outside the numeric range")
        rank, stat = _wald(b, covariance)
    except np.linalg.LinAlgError as exc:
        raise Unsupported("xtpoisson singular information or Wald covariance") from exc

    z = b / se
    margin = norm.ppf(0.975) * se
    stats = list(zip(b, se, z, 2 * norm.sf(abs(z)), b - margin, b + margin))
    if not np.isfinite(stats).all():
        raise Unsupported("xtpoisson coefficient table outside the numeric range")
    width = max(len(outcome.name), name_width(it, columns, time_labels=True))
    display_rows(it, columns, namew=width, time_labels=True)
    _print_cut(it, counts[singletons], "only one obs per group")
    _print_cut(it, counts[all_zero], "all zero outcomes")
    for col in omitted:
        it.print(f"note: {col.name} omitted because of collinearity.")
    it.print("")
    _print_model(it, panel, group_sizes, trace, rank, stat)
    it.print(f"(Std. err. adjusted for clustering on {panel})".rjust(width + NUMW))
    print_table(it, outcome.name, columns, stats, None, "Robust", stat="z", namew=width,
                number_format=_legacy_coef_number, time_labels=True)

    it.e = {"cmd": "xtpoisson", "N": float(len(rows)), "ll": trace[-1], "_b": b, "V": covariance,
            "_colnames": [col.name for col in columns], "_sample": mask,
            "_sample_epoch": ds.row_epoch, "_sample_ds": ds}
    it.r = {}
