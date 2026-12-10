"""Prais–Winsten regression with heteroskedastic panel-corrected covariance."""
import numpy as np
from scipy import stats as SS

from .. import fvars as FV
from ..dataset import TimeDeclaration
from ..errors import StataError, Unsupported
from ..fmt import gnum
from ..interp import command
from ..syntax import opt_lookup, parse_standard
from ..table import display_rows, name_width, print_table
from .data import row_mask
from .tsset import _integer_key


def _common_rho(residuals, codes, currents, num_panels):
    """Average the clipped panel slopes, weighted by the number of usable lags."""
    lags = currents - 1
    paired_panels = codes[currents]
    pair_counts = np.bincount(paired_panels, minlength=num_panels)
    paired = pair_counts > 0
    lag_energy = np.bincount(paired_panels, weights=residuals[lags] ** 2, minlength=num_panels)
    cross = np.bincount(paired_panels, weights=residuals[lags] * residuals[currents], minlength=num_panels)
    if not np.isfinite(lag_energy[paired]).all() or np.any(lag_energy[paired] == 0):
        raise Unsupported("xtpcse with an undefined panel autocorrelation")
    slopes = cross[paired] / lag_energy[paired]
    if not np.isfinite(slopes).all():
        raise Unsupported("xtpcse with a nonfinite panel autocorrelation")
    return float(np.average(np.clip(slopes, -1, 1), weights=pair_counts[paired])), bool(np.any(abs(slopes) > 1))


def _fit(y, x, codes, counts, currents):
    initial, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
    if rank < x.shape[1]:
        raise Unsupported("xtpcse with collinear regressors")
    rho, clipped = _common_rho(y - x @ initial, codes, currents, len(counts))
    if not -1 < rho < 1:
        raise Unsupported("xtpcse with common autocorrelation at a stationarity boundary")

    start = np.ones(len(y), dtype=bool)
    start[currents] = False
    scale = np.sqrt(1 - rho**2)
    transformed_y, transformed_x = y.copy(), x.copy()
    transformed_y[start] *= scale
    transformed_x[start] *= scale
    transformed_y[currents] -= rho * y[currents - 1]
    transformed_x[currents] -= rho * x[currents - 1]

    q, r = np.linalg.qr(transformed_x, mode="reduced")
    b = np.linalg.solve(r, q.T @ transformed_y)
    residuals = transformed_y - transformed_x @ b
    squares = residuals**2
    variances = np.bincount(codes, weights=squares) / counts
    influence = np.linalg.solve(r, q.T) * np.sqrt(variances[codes])
    covariance = influence @ influence.T
    tss = np.sum((transformed_y - transformed_y.mean()) ** 2)
    if not np.isfinite(tss) or tss <= 0:
        raise Unsupported("xtpcse with undefined transformed total sum of squares")
    r2 = 1 - squares.sum() / tss
    return b, covariance, rho, r2, clipped


def _independent_columns(x, cols):
    """Forward sweep with the constant first, using regress's matrix-rank tolerance."""
    _, singular, right = np.linalg.svd(x, full_matrices=x.shape[0] < x.shape[1])
    relative_tol = max(x.shape) * np.finfo(x.dtype).eps
    tol = singular[0] * relative_tol
    low, high = tol / 100, tol * 100
    rank = np.count_nonzero(singular > tol)
    if rank == x.shape[1] and singular[-1] > high:
        return np.arange(rank), frozenset(), right[rank:].T

    plain, factors = [], []
    for j, col in enumerate(cols):
        (factors if col.term.interaction or col.term.comps[0].factor else plain).append(j)
    kept = []
    basis = np.empty((len(x), rank), order="F")
    for j in [len(cols), *plain, *factors]:
        q = basis[:, :len(kept)]
        residual = x[:, j] - q @ (q.T @ x[:, j])
        residual -= q @ (q.T @ residual)
        pivot = np.linalg.norm(residual)
        if low <= pivot <= high or (pivot > high and len(kept) == rank):
            raise Unsupported("xtpcse rank decision not settled")
        if pivot > high:
            basis[:, len(kept)] = residual / pivot
            kept.append(j)
        else:
            cols[j].omitted = True
    if len(kept) != rank:
        raise Unsupported("xtpcse rank decision not settled")
    null = right[rank:].T
    names = [c.name for c in cols] + ["_cons"]
    support = frozenset(name for name, weight in zip(names, np.linalg.norm(null, axis=1))
                        if weight > relative_tol)
    return np.array(sorted(kept)), support, null


def _notes(shown):
    for col in shown:
        if col.status == "empty":
            yield f"note: {col.name} identifies no observations in the sample"
        elif col.omitted:
            yield f"note: {col.name} omitted because of collinearity"


def _display_rows(it, cols, width):
    for row in display_rows(it, cols, namew=width, legacy=True):
        if row[0] == "irow" and cols[row[2]].status == "empty":
            _, labels, j = row
            for label in labels[:-1]:
                yield ("head", label + " ", "#")
            yield ("row", labels[-1], j, True, True)
        else:
            yield row


def _print_header(it, panel, time, n, counts, balanced, gaps, clipped, k, r2, chi2, notes):
    def line(left, label, value):
        it.print(f"{left:<48}{label:<18}={value:>11}")

    def count(label, value):
        return f"{label:<27}={value:>10,}"

    it.print()
    if gaps:
        it.print(f"Number of gaps in sample:  {gaps}")
        it.print("(note: computations for rho restarted at each gap)")
    if clipped:
        it.print("(note: estimates of rho outside [-1,1] bounded to be in the range [-1,1])")
    for note in notes:
        it.print_wrapped(note)
    if gaps or clipped or notes:
        it.print()
    it.print("Prais-Winsten regression, heteroskedastic panels corrected standard errors")
    it.print()
    line(f"{'Group variable:':<18}{panel}", "Number of obs", f"{n:,}")
    line(f"{'Time variable:':<18}{time}", "Number of groups", f"{len(counts):,}")
    balance = "balanced" if balanced else "unbalanced"
    it.print(f"{'Panels:':<18}{f'heteroskedastic ({balance})':<30}Obs per group:")
    for left, label, val in [
        ("Autocorrelation:  common AR(1)", "min", str(counts.min())),
        ("", "avg", gnum(n / len(counts), 10)),
        ("", "max", str(counts.max())),
    ]:
        line(left, f"{label:>17} ", val)
    line(count("Estimated covariances", len(counts)), "R-squared", f"{r2:.4f}")
    line(count("Estimated autocorrelations", 1), f"Wald chi2({k - 1})", f"{chi2:.2f}")
    line(count("Estimated coefficients", k), "Prob > chi2", f"{SS.chi2.sf(chi2, k - 1):.4f}")
    it.print()


def _declaration(ds):
    declaration = ds.time_declaration
    if declaration is not None:
        if declaration.panel is None or declaration.time is None:
            raise Unsupported("xtpcse without declared panel and time variables")
        return declaration

    # The DTA reader preserves the declaration as dataset characteristics.
    # Prefer an explicit xtset or tsset when one has run in this session.
    saved = ds.chars.get("_dta", {})
    panel, time = saved.get("_TSpanel"), saved.get("_TStvar")
    if not panel or not time or panel == time or not ds.has(panel) or not ds.has(time):
        raise Unsupported("xtpcse without declared panel and time variables")
    if saved.get("_TSdelta") != "+1.0000000000000X+000":
        raise Unsupported("xtpcse with a saved time declaration other than unit delta; declare it with xtset")
    return TimeDeclaration(ds.var(panel), ds.var(time), 1)


@command("xtpcse")
def cmd_xtpcse(it, rest):
    try:
        parsed = parse_standard(rest, using=False)
        options = opt_lookup(parsed.options, "HETonly CORRelation()")
    except StataError as exc:
        raise Unsupported(f"xtpcse option ({exc.msg})") from exc
    corr = options.get("correlation", "")
    if options.get("hetonly") is not True or str(corr).strip().lower() != "ar1" or len(options) != 2:
        raise Unsupported("xtpcse requires hetonly corr(ar1)")
    if parsed.weight or parsed.exp is not None:
        raise Unsupported("xtpcse with weights or an expression")

    ds = it.ds
    declaration = _declaration(ds)
    panel, time, delta = declaration
    for key in declaration.keys:
        _integer_key(key)
    words = parsed.varlist.split()
    if len(words) < 2:
        raise Unsupported("xtpcse requires an outcome and regressors")
    outcome = ds.find(words[0])
    if outcome.isstr:
        raise StataError("type mismatch", 109)
    terms = FV.parse(ds, " ".join(words[1:]))
    if any(comp.time for term in terms for comp in term.comps):
        raise Unsupported("xtpcse with time-series operators")
    variables = [outcome.name, panel.name, time.name, *FV.variables(terms)]
    mask = FV.complete_cases(ds, variables, row_mask(it, parsed))
    rows = np.flatnonzero(mask)
    if not len(rows):
        raise StataError("no observations", 2000)
    rows = rows[np.lexsort((time.data[rows], panel.data[rows]))]
    times = time.data[rows].astype(np.int64)
    _, codes, counts = np.unique(panel.data[rows], return_inverse=True, return_counts=True)
    same_panel = codes[1:] == codes[:-1]
    distances = np.diff(times)
    if np.any(same_panel & (distances == 0)):
        raise StataError("repeated time values within panel", 451)
    if np.any(distances[same_panel] % delta):
        raise Unsupported("xtpcse with sample times off the delta grid")
    currents = np.flatnonzero(same_panel & (distances == delta)) + 1
    if not len(currents):
        raise Unsupported("xtpcse without consecutive observations")
    gaps = int(np.count_nonzero(same_panel & (distances != delta)))
    balanced = bool(np.all(counts == counts[0]) and np.all(times.reshape(len(counts), -1) == times[:counts[0]]))

    shown = FV.design(ds, terms, rows, empty_cells=True)
    cols = [c for c in shown if c.status != "empty"]
    if not cols:
        raise Unsupported("xtpcse has no estimable regressors")
    y = outcome.data[rows].astype(float)
    x = np.column_stack([c.data for c in cols] + [np.ones(len(rows))])
    if not np.isfinite(x).all():
        raise Unsupported("xtpcse with nonfinite regressors")
    try:
        kept, support, null = _independent_columns(x, cols)
        if any(c.term.interaction and c.name in support for c in cols):
            # Collinear interaction cells: the printed coefficients and p-values of every term in the
            # null-space support depend on which term is omitted. In both open witnesses the published
            # table omits other terms than its own notes name, so no printed convention is settled.
            raise Unsupported("xtpcse with collinear factor interactions; the printed coefficients "
                              "depend on which term is omitted")
        k = len(kept)
        if len(rows) <= k:
            raise StataError("insufficient observations", 2001)
        if k < 2:
            raise Unsupported("xtpcse with no retained regressors")
        b, covariance, rho, r2, clipped = _fit(y, x[:, kept], codes, counts, currents)
        slopes = b[:-1]
        chi2 = float(slopes @ np.linalg.solve(covariance[:-1, :-1], slopes))
    except np.linalg.LinAlgError as exc:
        raise Unsupported("xtpcse with a singular fit or covariance") from exc
    se = np.sqrt(np.diag(covariance))
    if not (np.isfinite(r2) and np.isfinite(chi2) and chi2 >= 0 and np.all(np.isfinite(se) & (se > 0))):
        raise Unsupported("xtpcse with invalid test statistics or standard errors")
    z = b / se
    margin = SS.norm.ppf(0.975) * se
    stats = list(zip(b, se, z, 2 * SS.norm.sf(abs(z)), b - margin, b + margin))
    if not np.isfinite(stats).all():
        raise Unsupported("xtpcse coefficient table outside the numeric range")
    fitted = {cols[j]: row for j, row in zip(kept[:-1], stats)}
    width = name_width(it, shown, depvar=outcome.name, legacy=True)
    display = list(_display_rows(it, shown, width))
    _print_header(it, panel.name, time.name, len(rows), counts, balanced, gaps, clipped, k, r2, chi2,
                  list(_notes(shown)))
    tail = [f"{'rho':>{width}} |{gnum(rho):>11}"]
    print_table(it, outcome.name, shown, [fitted.get(c) for c in shown], stats[-1], "Het-corrected", stat="z",
                legacy=True, namew=width, tail=tail, rows=display)

    full_b = np.zeros(len(cols) + 1)
    full_v = np.zeros((len(full_b), len(full_b)))
    full_b[kept] = b
    full_v[np.ix_(kept, kept)] = covariance
    names = [f"o.{c.name}" if c.omitted else c.name for c in cols] + ["_cons"]
    it.e = {"cmd": "xtpcse", "depvar": outcome.name, "N": float(len(rows)), "N_g": float(len(counts)),
            "rho": rho, "r2": r2, "chi2": chi2, "df": float(k - 1), "df_m": float(k - 1), "rank": float(k),
            "_b": full_b, "V": full_v, "_colnames": names, "_cols": cols,
            "_fullnames": [c.name for c in cols] + ["_cons"], "_collinear": support, "_null": null,
            "_sample": mask, "_sample_epoch": ds.row_epoch, "_sample_ds": ds, "_design_rows": rows}
    it.r = {}
