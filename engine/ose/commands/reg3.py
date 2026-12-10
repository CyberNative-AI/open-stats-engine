"""Noniterated three-stage least squares for plain simultaneous equations."""

import re
import textwrap

import numpy as np
from scipy import stats
from scipy.linalg import block_diag, cholesky, solve_triangular
from scipy.linalg.lapack import dpstrf

from .. import fvars as FV
from ..errors import StataError, Unsupported
from ..fmt import gnum
from ..interp import command
from ..table import NAMEW, NUMW, abbrev, coef_line, memory_names

EQUATION = re.compile(r"\(\s*([A-Za-z_]\w*(?:\s+[A-Za-z_]\w*)+)\s*\)", re.ASCII)
# The witness separates the final two sweep pivots by nearly six orders of
# magnitude. Require agreement across the gap instead of choosing a cutoff.
WALD_PIVOT_LOW = 2e-24
WALD_PIVOT_HIGH = 1e-18


class _SystemResults:
    """Invalidate the previous fit while keeping reg3 post-estimation unavailable."""

    def _refuse(self, *_args):
        raise Unsupported("post-estimation after reg3")

    __getattr__ = __getitem__ = __setitem__ = __delitem__ = _refuse
    __contains__ = __iter__ = __len__ = __bool__ = _refuse


def _normalize(matrix):
    scales = np.linalg.norm(matrix, axis=0)
    if np.any(scales <= 0):
        raise ValueError("zero column in design or instruments")
    return matrix / scales, scales


def _qr(matrix):
    if np.linalg.matrix_rank(matrix) != matrix.shape[1]:
        raise ValueError("rank-deficient instruments or unidentified system")
    return np.linalg.qr(matrix, mode="reduced")


def fit_3sls(outcomes, designs, instruments):
    """Return stacked coefficients and their covariance for the complete sample."""
    n, m = outcomes.shape
    z, _ = _normalize(instruments)
    q, _ = _qr(z)
    projected_y = q.T @ outcomes

    scales = []
    projected_x = []
    errors = np.empty_like(outcomes)
    for i, design in enumerate(designs):
        x, scale = _normalize(design)
        px = q.T @ x
        qx, rx = _qr(px)
        b_2sls = solve_triangular(rx, qx.T @ projected_y[:, i])
        errors[:, i] = outcomes[:, i] - x @ b_2sls
        scales.append(scale)
        projected_x.append(px)

    # Whiten the equation blocks with the Cholesky factor of Sigma. Q reduces
    # each block to the instrument dimension without forming an N-by-N projection.
    lower = cholesky(errors.T @ errors / n, lower=True)
    system_x = block_diag(*projected_x)
    white_x = solve_triangular(lower, system_x.reshape(m, -1), lower=True).reshape(system_x.shape)
    white_y = solve_triangular(lower, projected_y.T, lower=True).ravel()
    qx, rx = _qr(white_x)
    scale = np.concatenate(scales)
    beta = solve_triangular(rx, qx.T @ white_y) / scale
    inverse_r = solve_triangular(rx, np.eye(len(scale))) / scale[:, None]
    return beta, inverse_r @ inverse_r.T


def _model_chi2(slopes, covariance):
    # Pivot in the original units to determine the legacy test's restrictions.
    # Rescale the retained covariance before evaluating the quadratic form.
    relative = covariance / covariance.diagonal().max()
    _, pivots, rank, _ = dpstrf(relative, lower=True, tol=WALD_PIVOT_HIGH)
    _, _, rank_low, _ = dpstrf(relative, lower=True, tol=WALD_PIVOT_LOW)
    if rank == 0 or rank != rank_low or len(slopes) - rank > 1:
        raise Unsupported("reg3 Wald degrees of freedom outside the witnessed pivot range")
    keep = pivots[:rank] - 1
    retained = covariance[np.ix_(keep, keep)]
    se = np.sqrt(retained.diagonal())
    lower = cholesky(retained / se[:, None] / se, lower=True)
    standardized = solve_triangular(lower, slopes[keep] / se, lower=True)
    chi2 = float(standardized @ standardized)
    return rank, chi2, stats.chi2.sf(chi2, rank)


def _summary(y, design, b, covariance):
    n = len(y)
    residual = y - design @ b
    rss = residual @ residual
    centered = y - y.mean()
    tss = centered @ centered
    if tss <= 0:
        raise Unsupported("reg3 with a constant outcome")
    rank, chi2, p = _model_chi2(b[:-1], covariance[:-1, :-1])
    rmse, r2 = np.sqrt(rss / n), 1 - rss / tss
    if not np.isfinite([rmse, r2, chi2, p]).all():
        raise Unsupported("reg3 summary outside the numeric range")
    return rank, rmse, r2, chi2, p


def _variable_lines(label, names):
    return [line + " " for line in textwrap.wrap(
        " ".join(names), width=76,
        initial_indent=label, subsequent_indent=" " * 5,
        break_long_words=False, break_on_hyphens=False,
    )]


def _table(equations, instruments, outcomes, designs, beta, covariance, in_memory):
    n = len(outcomes)
    summary_rule = "-" * 70
    coef_rule = "-" * (NAMEW + NUMW)
    divider = "-" * (NAMEW + 1) + "+" + "-" * (NUMW - 2)
    summary = []
    detail = []
    start = 0
    for i, (outcome, *regressors) in enumerate(equations):
        stop = start + len(regressors) + 1
        b, v = beta[start:stop], covariance[start:stop, start:stop]
        rank, rmse, r2, chi2, p = _summary(outcomes[:, i], designs[i], b, v)
        line = f"{outcome:<14}{n:7d}{rank:7d}{gnum(rmse):>12}{r2:10.4f}{chi2:11.2f}{p:9.4f}"
        if len(line) != len(summary_rule):
            raise Unsupported("reg3 summary exceeds the witnessed field widths")
        summary.append(line)
        detail.extend((divider, f"{outcome:<{NAMEW}} |"))
        se = np.sqrt(v.diagonal())
        z = b / se
        margin = stats.norm.ppf(0.975) * se
        cells = np.column_stack((b, se, z, 2 * stats.norm.sf(abs(z)), b - margin, b + margin))
        if not np.isfinite(cells).all():
            raise Unsupported("reg3 coefficient table outside the numeric range")
        for name, row in zip((*regressors, "_cons"), cells):
            line = coef_line(abbrev(name, names=in_memory), False, *row, legacy=True)
            if len(line) != len(coef_rule):
                raise Unsupported("reg3 coefficient table exceeds the witnessed field widths")
            detail.append(line)
        start = stop

    summary_title = 'Equation          Obs  Parms        RMSE    "R-sq"       chi2        P'
    coef_title = "             |      Coef.   Std. Err.      z    P>|z|     [95% Conf. Interval]"
    return ["", "Three-stage least-squares regression", summary_rule, summary_title,
            summary_rule, *summary, summary_rule, "", coef_rule, coef_title, *detail, coef_rule,
            *_variable_lines("Endogenous variables:  ", [eq[0] for eq in equations]),
            *_variable_lines("Exogenous variables:   ", instruments), coef_rule]


@command("reg3")
def cmd_reg3(it, rest):
    matches = list(EQUATION.finditer(rest))
    if len(matches) < 2 or re.sub(EQUATION, "", rest).strip():
        raise Unsupported("reg3 requires parenthesized equations with plain variables and no options or weights")
    if it.by_rows is not None:
        raise Unsupported("reg3 with a by prefix")
    if it.version not in (None, 10) or it.linesize() not in (80, 81):
        raise Unsupported("reg3 layout for this version or line width")
    ds = it.ds
    variables = {name: ds.find(name) for name in dict.fromkeys(
        word for match in matches for word in match[1].split()
    )}
    if any(v.isstr for v in variables.values()):
        raise StataError("type mismatch", 109)
    equations = [[variables[name].name for name in match[1].split()] for match in matches]
    endogenous = {eq[0] for eq in equations}
    if (len(endogenous) != len(equations) or any(len(set(eq)) != len(eq) for eq in equations)
            or any(len(eq[0]) > NAMEW for eq in equations)):
        raise Unsupported("reg3 requires distinct short outcomes and no repeated variable within an equation")
    regressors = dict.fromkeys(name for eq in equations for name in eq[1:])
    if not endogenous.intersection(regressors):
        raise Unsupported("reg3 requires an endogenous regressor")
    exogenous = [name for name in regressors if name not in endogenous]
    names = dict.fromkeys(name for eq in equations for name in eq)
    if "_cons" in names:
        raise Unsupported("reg3 with a variable named _cons")
    sample = FV.complete_cases(ds, names, np.ones(ds.N, dtype=bool))
    n = np.count_nonzero(sample)
    if not n:
        raise StataError("no observations", 2000)
    if n <= len(exogenous) + 1 or any(len(eq) > len(exogenous) + 1 for eq in equations):
        raise Unsupported("reg3 with insufficient observations or instruments")
    values = {name: ds.var(name).data[sample] for name in names}
    outcomes = np.column_stack([values[eq[0]] for eq in equations])
    constant = np.ones(n)
    designs = [np.column_stack([*(values[name] for name in eq[1:]), constant]) for eq in equations]
    instruments = np.column_stack([*(values[name] for name in exogenous), constant])
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            beta, covariance = fit_3sls(outcomes, designs, instruments)
            lines = _table(equations, exogenous, outcomes, designs, beta, covariance, memory_names(it))
    except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
        raise Unsupported(f"reg3: {exc}") from exc

    it.e = _SystemResults()
    for line in lines:
        it.print(line)
