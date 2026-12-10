"""Panel fixed-effects regression with Driscoll–Kraay standard errors."""

from decimal import Decimal
import re

import numpy as np
from scipy import stats as SS
from scipy.linalg import cholesky_banded

from .. import fvars as FV
from .. import missing as M
from ..errors import StataError, Unsupported
from ..interp import command
from ..syntax import parse_standard
from ..table import NUMW, coef_line, display_rows, zero_line
from .data import row_mask
from .tsset import _integer_key

NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
DESIGN_TIE = 1e-10
F_SAFETY_FACTOR = 100


def _within(y, x, panel):
    _, groups, counts = np.unique(panel, return_inverse=True, return_counts=True)
    data = np.column_stack((y, x))
    totals = np.zeros((len(counts), data.shape[1]))
    np.add.at(totals, groups, data)
    demeaned = data - (totals / counts[:, None])[groups]
    return demeaned + data.mean(axis=0), demeaned[:, 0]


def _fit(outcome, design, demeaned_y, time):
    n, k = design.shape
    periods, dates = np.unique(time, return_inverse=True)
    t = len(periods)
    if n <= k or t < 2:
        raise ValueError("insufficient observations or time periods")
    if np.any(np.diff(periods) != 1):
        raise ValueError("sample periods must be consecutive")
    within_tss = demeaned_y @ demeaned_y
    if not within_tss > 0:
        raise ValueError("the outcome must vary within panels")

    q, r = np.linalg.qr(design, mode="reduced")
    b = np.linalg.solve(r, q.T @ outcome)
    residuals = outcome - design @ b
    scores = np.zeros((t, k))
    np.add.at(scores, dates, design * residuals[:, None])
    inverse_r = np.linalg.solve(r, np.eye(k))
    influence = (scores @ inverse_r) @ inverse_r.T

    # Hoechle (2007), §4.4. Capping by T−1 avoids unavailable lags on short panels.
    lag = min(t - 1, int(4 * (t / 100) ** (2 / 9)))
    # Factor the Bartlett kernel in its banded form. This avoids a T × T matrix
    # and lets the Wald statistic use the score factor before squaring its condition.
    weights = 1 - np.arange(lag + 1) / (lag + 1)
    bartlett = np.repeat(weights[:, None], t, axis=1)
    lower = cholesky_banded(bartlett, lower=True)
    weighted = lower[0, :, None] * influence
    for distance in range(1, lag + 1):
        weighted[:-distance] += lower[distance, :-distance, None] * influence[distance:]

    correction = (t / (t - 1)) * ((n - 1) / (n - k))
    weighted *= np.sqrt(correction)
    covariance = weighted.T @ weighted
    r2 = 1 - (residuals @ residuals) / within_tss
    return b, covariance, lag, r2, weighted


def fit_within(y, x, panel, time):
    """Fit an already selected full-rank design, with unit-spaced sample periods."""
    z, yw = _within(y, x, panel)
    design = z[:, 1:]
    if np.linalg.matrix_rank(design) != x.shape[1]:
        raise ValueError("the selected regression columns must have full rank")
    b, covariance, lag, r2, _ = _fit(z[:, 0], design, yw, time)
    return b, covariance, lag, r2


def _sweep_pivots(matrix, rank, tie=0):
    """Select independent columns by unscaled diagonal pivots of a Gram matrix."""
    work = matrix.copy()
    pivots = []
    for _ in range(rank):
        diagonal = work.diagonal()
        peak = diagonal.max()
        if peak <= 0 or not np.isfinite(peak):
            raise np.linalg.LinAlgError("non-positive sweep pivot")
        j = int(np.flatnonzero(diagonal >= peak * (1 - tie))[0])
        column = work[:, j].copy()
        work -= np.outer(column, column / work[j, j])
        work[j, :] = work[:, j] = 0
        pivots.append(j)
    return np.array(pivots, dtype=int)


def _unsettled_f(condition):
    return Unsupported(f"xtscc: model F not determined to the printed digit (covariance condition ≈ {condition:.3g})")


def _model_f(b, covariance, scores):
    # Rank on the score factor avoids squaring away the smallest singular values.
    # The OLS normal equations make the unweighted period scores sum to zero.
    rank = min(len(scores) - 1, np.linalg.matrix_rank(scores)) if len(b) else 0
    condition = np.inf
    if rank == 0:
        raise _unsettled_f(condition)
    try:
        pivots = _sweep_pivots(covariance, rank)
        r = np.linalg.qr(scores[:, pivots], mode="r")
        condition = np.linalg.cond(r) ** 2
        projected = np.linalg.solve(r.T, b[pivots])
    except np.linalg.LinAlgError as exc:
        raise _unsettled_f(condition) from exc
    f = float(projected @ projected / rank)
    if not np.isfinite(f) or not np.isfinite(condition):
        raise _unsettled_f(condition)
    fixed = f"{f:.2f}"
    printed = fixed if len(fixed) <= 10 else f"{f:.2e}"
    half_unit = 0.5 * 10.0 ** Decimal(printed).as_tuple().exponent
    if F_SAFETY_FACTOR * condition * np.finfo(float).eps * abs(f) >= half_unit:
        raise _unsettled_f(condition)
    return f, printed, rank


def _panel_keys(ds):
    declaration = ds.time_declaration
    if declaration is None:
        saved = ds.chars.get("_dta", {})
        panel, time = saved.get("_TSpanel"), saved.get("_TStvar")
        if not panel or not time or panel == time or not ds.has(panel) or not ds.has(time):
            raise Unsupported("xtscc without declared panel and time variables")
        delta = 1 if saved.get("_TSdelta") == "+1.0000000000000X+000" else None
        panel, time = ds.var(panel), ds.var(time)
    else:
        panel, time, delta = declaration
    if panel is None or time is None or delta != 1:
        raise Unsupported("xtscc requires panel and time variables with unit delta")
    for key in (panel, time):
        _integer_key(key)
    return panel, time


def _columns(ds, regressors, time, rows):
    terms = FV.parse(ds, " ".join(regressors))
    cols = FV.design(ds, terms, rows)
    factor = FV.Term([FV.Comp(time.name, True)])
    # The old layout reports the full factor support, even for excluded years.
    levels = np.unique(time.data[time.data < M.SYSMISS])
    if levels[0] < 0:
        raise Unsupported("xtscc with negative time factor levels")
    for level in levels:
        col = FV.Column(f"{int(level)}.{time.name}", time.data[rows] == level, factor, [level])
        if level == levels[0] and not col.data.any():
            col.status = "empty"
        cols.append(col)
    constant = FV.Term([FV.Comp("_cons", False)])
    cols.append(FV.Column("_cons", np.ones(len(rows)), constant, [None]))
    return cols


def _print_fit(it, depvar, panel, n, groups, lag, r2, f_text, slopes, df, p, cols, stats):
    # Factor column names include the variable suffix, which is printed on its own line.
    width = max(12, len(depvar), *(len(col.term.vars[0]) for col in cols),
                *(len(str(int(col.levels[0]))) + 1 for col in cols if col.term.comps[0].factor))
    labels = display_rows(it, cols, namew=width, legacy=True)

    def header(left, title, value):
        it.print(f"{left:<49}{title:<18}={value:>10}")

    it.print()
    header("Regression with Driscoll-Kraay standard errors", "Number of obs", str(n))
    header("Method: Fixed-effects regression", "Number of groups", str(groups))
    header(f"Group variable (i): {panel}", f"F({slopes:3d},{df:6d})", f_text)
    header(f"maximum lag: {lag}", "Prob > F", f"{p:.4f}")
    header("", "within R-squared", f"{r2:.4f}")
    it.print()
    rule = "-" * (width + NUMW)
    it.print(rule)
    it.print(" " * (width + 1) + "|             Drisc/Kraay")
    it.print(f"{depvar:>{width}} |      Coef.   Std. Err.      t    P>|t|     [95% Conf. Interval]")
    it.print("-" * (width + 1) + "+" + "-" * (NUMW - 2))
    for label in labels:
        if label[0] == "blank":
            it.print(" " * (width + 1) + "|")
        elif label[0] == "head":
            it.print(f"{label[1]:>{width}} |")
        else:
            _, name, j, indent, _ = label
            if stats[j] is None:
                it.print(zero_line(name, indent, width, cols[j].status))
            else:
                it.print(coef_line(name, indent, *stats[j], namew=width, legacy=True))
    it.print(rule)
    it.print()


@command("xtscc")
def cmd_xtscc(it, rest):
    try:
        parsed = parse_standard(rest, using=False)
    except StataError as exc:
        raise Unsupported(f"xtscc syntax ({exc.msg})") from exc
    if parsed.opt_text.strip() != "fe":
        raise Unsupported("xtscc supports only fe with the default lag")
    if parsed.weight or parsed.in_ is not None or parsed.exp is not None:
        raise Unsupported("xtscc with weights, an in range or an assignment")
    words = parsed.varlist.split()
    if (len(words) < 3 or not all(NAME.fullmatch(word) for word in words[:-1])
            or not words[-1].startswith("i.") or not NAME.fullmatch(words[-1][2:])):
        raise Unsupported("xtscc requires an outcome, plain regressors and a final time factor")

    ds = it.ds
    outcome = ds.find(words[0])
    regressors = [ds.find(word).name for word in words[1:-1]]
    panel, time = _panel_keys(ds)
    if ds.find(words[-1][2:]).name != time.name:
        raise Unsupported("xtscc requires the declared time variable as the factor")
    if outcome.isstr:
        raise StataError("type mismatch", 109)
    mask = FV.complete_cases(ds, [outcome.name, panel.name, time.name, *regressors], row_mask(it, parsed))
    rows = np.flatnonzero(mask)
    if not len(rows):
        raise StataError("no observations", 2000)
    keys = np.column_stack((panel.data[rows], time.data[rows]))
    if len(np.unique(keys, axis=0)) != len(rows):
        raise StataError("repeated time values within panel", 451)
    cols = _columns(ds, regressors, time, rows)
    x = np.column_stack([col.data for col in cols])
    z, yw = _within(outcome.data[rows], x, keys[:, 0])
    design = z[:, 1:]
    if not np.isfinite(z).all():
        raise Unsupported("xtscc design outside the numeric range")
    try:
        rank = np.linalg.matrix_rank(design)
        keep = np.sort(_sweep_pivots(design.T @ design, rank, DESIGN_TIE))
        b, covariance, lag, r2, scores = _fit(z[:, 0], design[:, keep], yw, keys[:, 1])
    except (ValueError, np.linalg.LinAlgError) as exc:
        raise Unsupported(f"xtscc: {exc}") from exc

    slopes = keep < len(cols) - 1
    df = len(np.unique(keys[:, 1])) - 1
    if not np.isfinite(covariance).all() or not np.isfinite(r2) or np.any(covariance.diagonal() <= 0):
        raise Unsupported("xtscc with invalid coefficient variances or within R-squared")
    f, f_text, f_rank = _model_f(b[slopes], covariance[np.ix_(slopes, slopes)], scores[:, slopes])
    p = SS.f.sf(f, f_rank, df)
    se = np.sqrt(covariance.diagonal())
    t = b / se
    margin = SS.t.ppf(0.975, df) * se
    stats = np.column_stack((b, se, t, 2 * SS.t.sf(abs(t), df), b - margin, b + margin))
    if not np.isfinite(stats).all():
        raise Unsupported("xtscc coefficient table outside the numeric range")
    table = [None] * len(cols)
    for j, row in zip(keep, stats):
        table[j] = row
    for j, col in enumerate(cols):
        col.omitted = table[j] is None

    groups = len(np.unique(keys[:, 0]))
    _print_fit(it, outcome.name, panel.name, len(rows), groups, lag, r2, f_text, int(slopes.sum()), df, p, cols, table)
    full_b = np.zeros(len(cols))
    full_v = np.zeros((len(cols), len(cols)))
    full_b[keep] = b
    full_v[np.ix_(keep, keep)] = covariance
    it.e = {"cmd": "xtscc", "depvar": outcome.name, "N": float(len(rows)), "N_g": float(groups),
            "df_m": float(slopes.sum()), "df_r": float(df), "r2": r2, "r2_w": r2, "F": f,
            "_b": full_b, "V": full_v, "_colnames": [col.name for col in cols], "_cols": cols[:-1],
            "_sample": mask, "_sample_epoch": ds.row_epoch, "_sample_ds": ds}
    it.r = {}
