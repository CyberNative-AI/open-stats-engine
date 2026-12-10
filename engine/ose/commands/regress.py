"""regress (least squares) with robust or one-way clustered standard errors; testparm and lincom after it.

Every number printed here is recorded in docs/estimators/regress.md with its formula, source and
the independent check. The layout comes from open-list logs (3EDO2Y: 173 `reg ..., vce(robust)`
tables and 14 `testparm`; 9N6PBH: 30 `reg ..., cl(id)` tables, 8 `lincom`, 4 factor `testparm`).
5T2U2K pins the unadjusted layout (12 plain `reg`, Source/SS/df/MS block).
R7RYIV pins analytic weights with clustered errors and a redundant group slope.
Unwitnessed weighting, omission and joint-test shapes raise Unsupported.
"""
import math
import re

import numpy as np
from scipy import stats as SS
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .. import fvars as FV
from .. import missing as M
from ..errors import StataError, Unsupported
from ..fmt import gnum, lead, strip0
from ..interp import command, require_identified_coefficients
from ..syntax import opt_lookup, parse_standard
from ..table import NUMW, abbrev, coef_line, display_rows, memory_names, name_width, print_table
from .test import print_constraint
from .data import eval_expr, row_mask

_VARIABLE = r"[A-Za-z_][A-Za-z0-9_]*"
_LAGGED_FACTORS = re.compile(rf"[Ll]\.\(\s*(.*?)\s*\)\s+(i\.{_VARIABLE})\s+(i\.{_VARIABLE})")
_LAG_MEMBER = re.compile(rf"(?:(i|c)\.)?({_VARIABLE})")

LEFT = 48      # header: left block, then an 18-wide label, '=', an 11-wide value (3EDO2Y)
WEIGHTED_LL_REFUSAL = "weighted regress log likelihood"


def _dependent_indicators(X, cols, rank):
    """Columns to omit when 0/1 indicators are collinear with each other and the intercept (docs/estimators/regress.md,
    "Collinear indicators under cluster()"). X holds the retained predictors and, last, the intercept.

    Greedy order: the intercept first, then repeatedly the predictor with the largest sum of squares left after removing
    what the chosen columns explain; a tie goes to the later column. The columns never chosen are omitted. None when the
    dependency reaches a column that is not a plain 0/1 predictor, so every other design keeps refusing."""
    k = X.shape[1]
    null = np.linalg.svd(X, full_matrices=False)[2][rank:]
    support = np.nonzero(np.abs(null).max(axis=0) > 1e-8)[0]
    for j in support:
        if j == k - 1:
            continue
        col, data = cols[j], X[:, j]
        plain = not col.term.interaction and not col.term.comps[0].factor and col.term.comps[0].time is None
        if not plain or not np.all((data == 0) | (data == 1)) or np.all(data == data[0]):
            return None
    left = X.astype(np.float64).copy()
    unit = left[:, k - 1] / np.linalg.norm(left[:, k - 1])
    left[:, :k - 1] -= np.outer(unit, unit @ left[:, :k - 1])
    waiting = list(range(k - 1))
    for _ in range(rank - 1):
        size = np.array([left[:, j] @ left[:, j] for j in waiting])
        tied = np.nonzero(size >= size.max() * (1 - 1e-9))[0]
        pick = waiting.pop(int(tied[-1]))
        unit = left[:, pick] / np.sqrt(size[int(tied[-1])])
        for j in waiting:
            left[:, j] -= (unit @ left[:, j]) * unit
    if any(left[:, j] @ left[:, j] > 1e-9 * (X[:, j] @ X[:, j]) for j in waiting):
        return None
    return set(waiting)


def _spanned_numeric_column(X, cols, rank):
    """The one column to omit when a numeric predictor that is not 0/1 is an exact combination of 0/1 indicators and the
    intercept (docs/estimators/regress.md, "A numeric predictor spanned by indicators"). X holds the retained predictors
    and, last, the intercept. Returns {index} or None; None keeps the refusal.

    Only the shape the J0ALHI log witnesses is taken: one rank deficiency that includes the intercept; exactly one column in the
    dependency is not a 0/1 predictor, it is a plain predictor that varies, and it comes after every other column of the dependency in the
    command; the rest of the dependency is plain 0/1 predictors and the intercept. The residual of that column on the
    others must be zero to a relative 1e-9 (a nearer miss is not an exact dependency and refuses)."""
    k = X.shape[1]
    if rank != k - 1:
        return None
    null = np.linalg.svd(X, full_matrices=False)[2][rank:]
    named = np.nonzero(np.abs(null).max(axis=0) > 1e-8)[0]
    if k - 1 not in named:
        return None                          # the witness's dependency includes the intercept
    support = [j for j in named if j != k - 1]
    odd = []
    for j in support:
        col, data = cols[j], X[:, j]
        main = not col.term.interaction and col.term.comps[0].time is None
        if not main or np.all(data == data[0]):
            return None
        if not np.all((data == 0) | (data == 1)):
            if col.term.comps[0].factor:
                return None
            odd.append(j)
    if len(odd) != 1 or odd[0] != support[-1]:
        return None
    j = odd[0]
    rest = np.delete(X, j, axis=1).astype(np.float64)
    target = X[:, j].astype(np.float64)
    fit = rest @ np.linalg.lstsq(rest, target, rcond=None)[0]
    if np.sum((target - fit) ** 2) > 1e-9 * np.sum(target ** 2):
        return None
    return {j}


def _gaussian_ll(n, ss):
    # Log the quotient by subtracting logs so that a positive SS/n cannot underflow.
    return -n / 2 * (1 + math.log(2 * math.pi) + math.log(ss) - math.log(n))


def _log_likelihood(n, rss, tss):
    """e(ll) and e(ll_0): the Gaussian log likelihood at the fit and at the constant-only fit.

    Both use the stored N and the stored sums of squares; for probability weights those are the
    sums with the weights scaled to total N (K9JONG: 8 pweight and 4 iweight `ereturn list`
    blocks, both values to the printed 16 digits)."""
    out, unpinned = {}, {}
    for key, ss in (("ll", rss), ("ll_0", tss)):
        if 0 < ss < math.inf:
            out[key] = _gaussian_ll(n, ss)
        else:
            unpinned[key] = "Gaussian log likelihood needs a positive, finite sum of squares"
    if unpinned:
        out["_unpinned"] = unpinned
    return out


def _hdr(left, label, value):
    return f"{left:<{LEFT}}{label:<18}={value:>11}"


def rmse_text(x):
    """Root MSE as the log prints it: an automatic %7.0g field without the leading zero.

    That is five significant digits from .1 up (.31872, 6.0417) and five decimals
    below .1 (.09352, .03236). Below .01 the open logs hold no unweighted value, and
    the five-decimal rule and a four-significant-digit rule disagree there
    (.00935 against .009348), so the engine refuses instead of choosing.
    """
    if not (.01 <= abs(x) < 1e5):
        raise Unsupported("regress: Root MSE outside the range seen in a log (format not pinned)")
    return gnum(x, w=7)


def _vce(o):
    """('robust', None) | ('cluster', varname) | (None, None) from robust / cl() / vce()."""
    kinds = []
    if "robust" in o:
        kinds.append(("robust", None))
    if "cluster" in o:
        kinds.append(("cluster", str(o["cluster"]).strip()))
    if "vce" in o:
        v = str(o["vce"]).split()
        if len(v) == 1 and "robust".startswith(v[0]) and len(v[0]) >= 1:
            kinds.append(("robust", None))
        elif len(v) == 2 and "cluster".startswith(v[0]) and len(v[0]) >= 2:
            kinds.append(("cluster", v[1]))
        else:
            raise Unsupported(f"regress, vce({o['vce']}) (only robust and one-way cluster are pinned by a log)")
    clusters = {v for k, v in kinds if k == "cluster"}
    if len(clusters) > 1:
        raise Unsupported("regress with two different cluster variables")
    if clusters:
        return "cluster", clusters.pop()     # `robust cl(id)` is the clustered estimate
    return ("robust", None) if kinds else (None, None)


def cluster_codes(var, rows):
    """Integer group code per estimation-sample row for the cluster variable."""
    x = var.data[rows]
    if var.isstr:
        _, codes = np.unique(np.asarray(x, dtype=object).astype(str), return_inverse=True)
    else:
        _, codes = np.unique(x, return_inverse=True)
    return codes


def covariance_rank(V, what):
    """Rank of a coefficient covariance after scaling each coefficient to unit variance.

    Refuses a zero variance and a rank that changes across a 32-fold tolerance band."""
    k = V.shape[0]
    se = np.sqrt(np.diag(V))
    if not np.all(np.isfinite(se) & (se > 0)):
        raise Unsupported(f"{what} has a degenerate coefficient variance")
    singular = np.linalg.svd(V / np.outer(se, se), compute_uv=False)
    tol = singular[0] * k * np.finfo(float).eps
    rank = int(np.count_nonzero(singular > tol))
    if rank != np.count_nonzero(singular > 32 * tol):
        raise Unsupported(f"{what} has an unwitnessed covariance rank")
    return rank


def ols_robust(y, X):
    """OLS with a constant last; HC1 covariance. Returns b, V, e (residuals)."""
    N, k = X.shape
    XtX_inv = np.linalg.inv(X.T @ X)
    b = XtX_inv @ (X.T @ y)
    e = y - X @ b
    meat = (X * e[:, None]).T @ (X * e[:, None])
    V = XtX_inv @ meat @ XtX_inv * (N / (N - k))
    return b, V, e


def ols_robust_pweight(y, X, w):
    """Weighted least squares with a constant last; HC1 sandwich with the N/(N-k) factor.

    V = N/(N-k) (X'WX)^-1 (sum w_i^2 e_i^2 x_i x_i') (X'WX)^-1. Returns b, V, e (unweighted residuals)."""
    N, k = X.shape
    inv = np.linalg.inv(X.T @ (X * w[:, None]))
    b = inv @ (X.T @ (w * y))
    e = y - X @ b
    scores = X * (w * e)[:, None]
    return b, inv @ (scores.T @ scores) @ inv * (N / (N - k)), e


def ols_plain(y, X):
    """OLS with a constant last; conventional covariance s^2 (X'X)^-1. Returns b, V, e."""
    N, k = X.shape
    XtX_inv = np.linalg.inv(X.T @ X)
    b = XtX_inv @ (X.T @ y)
    e = y - X @ b
    return b, XtX_inv * float(e @ e) / (N - k), e


def _ss(x):
    """SS and MS cells: the 11-wide general format (9 significant digits: 347.291806, .238190444)."""
    if x != 0 and not (1e-4 <= abs(x) < 1e8):
        raise Unsupported("regress: sum of squares outside the range seen in a log (format not pinned)")
    return gnum(x, 11)


def anova(it, N, df_m, df_r, mss, rss, tss, F, pF, r2, r2a, rmse, df_t=None):
    """The unadjusted header (5T2U2K, 12 tables): a 12-wide Source column, SS/df/MS, then a
    16-wide label, '=', a 10-wide value on the right. Total df is N - 1, or N without a
    constant (A6Y1NS, 4 `reg ..., noconstant` tables)."""
    def right(label, value):
        return f"   {label:<16}={value:>10}"
    rule = "-" * 13 + "+" + "-" * 34
    cell = lambda name, ss, df: f"{name:>12} |{_ss(ss):>12}{df:>10,}{_ss(ss / df):>12}"
    it.print("")
    it.print(f"{'Source':>12} |       SS           df       MS   " + right("Number of obs", f"{N:,}"))
    it.print(rule + right(f"F({df_m}, {df_r})", f"{F:.2f}"))
    it.print(cell("Model", mss, df_m) + right("Prob > F", f"{pF:.4f}"))
    it.print(cell("Residual", rss, df_r) + right("R-squared", f"{r2:.4f}"))
    it.print(rule + right("Adj R-squared", f"{r2a:.4f}"))
    it.print(cell("Total", tss, N - 1 if df_t is None else df_t) + right("Root MSE", rmse_text(rmse)))
    it.print("")


def ols_cluster(y, X, codes):
    """OLS with a constant last; one-way cluster covariance with the G/(G-1)*(N-1)/(N-k) factor.

    Returns b, V, e, G."""
    N, k = X.shape
    XtX_inv = np.linalg.inv(X.T @ X)
    b = XtX_inv @ (X.T @ y)
    e = y - X @ b
    G = int(codes.max()) + 1
    U = cluster_scores(X, e, codes, G)
    V = XtX_inv @ (U.T @ U) @ XtX_inv * (G / (G - 1)) * ((N - 1) / (N - k))
    return b, V, e, G


def cluster_scores(X, residual, codes, groups):
    scores = np.zeros((groups, X.shape[1]))
    np.add.at(scores, codes, X * residual[:, None])
    return scores


def _redundant_slope(ds, terms, cols, rows, clvar, groups):
    """Find the one dependency witnessed in R7RYIV, using only the sample."""
    slopes = [c for c in cols if c.term.lone_slope]
    factors = [t.vars[0] for t in terms if not t.interaction and t.comps[0].factor]
    if (not slopes or len(factors) != 2 or clvar not in factors
            or any(t.interaction and not t.lone_slope for t in terms)):
        raise Unsupported("analytic-weight clustered regress requires two factor effects and a cluster-specific slope")
    factor, continuous = slopes[0].term.comps
    if factor.var != clvar:
        raise Unsupported("analytic-weight clustered regress with a slope outside the cluster factor")
    other = next(var for var in factors if var != clvar)
    _, first, codes = np.unique(ds.var(other).data[rows], return_index=True, return_inverse=True)
    pairs = np.unique(np.column_stack((groups, codes)), axis=0)
    if len(pairs) != (int(groups.max()) + 1) * len(first):
        raise Unsupported("analytic-weight clustered regress with incomplete factor-by-cluster cells "
                          "(model F degrees of freedom not pinned)")
    x = ds.var(continuous.var).data[rows]
    if not np.array_equal(x, x[first[codes]]):
        raise Unsupported("analytic-weight clustered regress slope varies within the second factor")
    # The group slopes sum to x, which is already in the span of the second
    # factor and constant. Keep the earlier terms and levels in design order.
    return slopes[-1]


def _analytic_cluster(it, depvar, terms, cols, rows, clvar, y, X, weights):
    ds = it.ds
    codes = cluster_codes(ds.var(clvar), rows)
    groups = int(codes.max()) + 1
    omitted = _redundant_slope(ds, terms, cols, rows, clvar, codes)
    omitted.omitted = True
    idx = [j for j, c in enumerate(cols) if not c.omitted] + [len(cols)]
    n, k = len(rows), len(idx)
    if n <= k or groups < 2:
        raise StataError("insufficient observations", 2001)
    total = float(weights.sum())
    if not np.isfinite(total) or total > M.MAXDOUBLE:
        raise Unsupported("analytic-weight regress weight total outside the numeric range")
    wn = (weights / total) * n
    scale = np.sqrt(wn)
    Z = X[:, idx] * scale[:, None]
    target = y * scale
    if not np.isfinite(Z).all() or not np.isfinite(target).all() or np.any(wn == 0):
        raise Unsupported("analytic-weight clustered regress scaled inputs outside the numeric range")
    spectrum = np.linalg.svd(Z, compute_uv=False)
    if spectrum[-1] <= 32 * spectrum[0] * max(Z.shape) * np.finfo(float).eps:
        raise Unsupported("analytic-weight clustered regress has additional or near collinearity")
    Q, R = np.linalg.qr(Z)
    b = np.linalg.solve(R, Q.T @ target)
    residual = target - Z @ b
    scores = cluster_scores(Z, residual, codes, groups)
    influences = np.linalg.solve(R, np.linalg.solve(R.T, scores.T))
    influences *= np.sqrt((groups / (groups - 1)) * ((n - 1) / (n - k)))
    V = influences @ influences.T
    se = np.sqrt(np.diag(V))
    if not np.all(np.isfinite(se) & (se > 0)):
        raise Unsupported("analytic-weight clustered regress has a degenerate coefficient variance")

    # Equilibrate the covariance for rank detection. The author logs' model
    # numerator df is one less than the covariance rank, including constant.
    normalized = influences / se[:, None]
    singular = np.linalg.svd(normalized @ normalized.T, compute_uv=False)
    tol = singular[0] * k * np.finfo(float).eps
    rank = int(np.count_nonzero(singular > tol))
    if rank != np.count_nonzero(singular > 32 * tol) or not (1 < rank < k and rank < groups):
        raise Unsupported("analytic-weight clustered regress has an unwitnessed covariance rank")
    df_m, df_r = rank - 1, groups - 1
    tcrit = SS.t.ppf(0.975, df_r)
    rss = float(residual @ residual)
    tss = float(wn @ (y - (wn @ y) / n) ** 2)
    if not np.isfinite(rss) or not np.isfinite(tss) or tss <= 0:
        raise Unsupported("analytic-weight clustered regress sums of squares outside the numeric range")
    r2 = 1 - rss / tss
    rmse = float(np.sqrt(rss / (n - k)))
    rmse_display = lead(f"{rmse:.5f}")
    w = name_width(it, cols, depvar=depvar, legacy=True)
    display_rows(it, cols, namew=w, legacy=True)

    stats = [None] * (len(cols) + 1)
    for j, coef, stderr in zip(idx, b, se, strict=True):
        t = coef / stderr
        row = (coef, stderr, t, 2 * SS.t.sf(abs(t), df_r), coef - tcrit * stderr, coef + tcrit * stderr)
        if not all(np.isfinite(row)) or max(abs(value) for value in row) > M.MAXDOUBLE:
            raise Unsupported("analytic-weight clustered regress coefficient table outside the numeric range")
        stats[j] = row
    it.print(f"(sum of wgt is {total:12.4e})")
    it.print_wrapped(f"note: {omitted.name} omitted because of collinearity")
    it.print("")
    it.print(_hdr("Linear regression", "Number of obs", f"{n:,}"))
    it.print(_hdr("", f"F({df_m}, {df_r})", "."))
    it.print(_hdr("", "Prob > F", "."))
    it.print(_hdr("", "R-squared", f"{r2:.4f}"))
    it.print(_hdr("", "Root MSE", rmse_display))
    it.print("")
    it.print(f"(Std. Err. adjusted for {groups:,} clusters in {clvar})".rjust(w + NUMW))
    print_table(it, depvar, cols, stats[:-1], stats[-1], "Robust", legacy=True)

    bfull = np.zeros(len(stats))
    Vfull = np.zeros((len(stats), len(stats)))
    bfull[idx] = b
    Vfull[np.ix_(idx, idx)] = V
    it.e = {"cmd": "regress", "depvar": depvar, "N": float(n), "r2": r2,
            "r2_a": 1 - (1 - r2) * (n - 1) / (n - k), "rmse": rmse,
            "F": M.SYSMISS, "df_r": float(df_r), "df_m": float(df_m), "rank": float(rank),
            "rss": rss, "mss": tss - rss, "vce": "cluster", "vcetype": "Robust",
            "N_clust": float(groups), "clustvar": clvar, "wtype": "aweight",
            "_unpinned": {"ll": WEIGHTED_LL_REFUSAL, "ll_0": WEIGHTED_LL_REFUSAL},
            "_b": bfull, "V": Vfull, "_colnames": [c.name for c in cols] + ["_cons"], "_cols": cols}


def _redundant_effect_levels(ds, rows, terms):
    """For each connected component, keep one reference for the second effect."""
    first, second = [ds.var(term.comps[0].var).data[rows] for term in terms]
    _, a = np.unique(first, return_inverse=True)
    levels, b = np.unique(second, return_inverse=True)
    a, b = a.ravel(), b.ravel()
    first_count = int(a.max()) + 1
    size = first_count + len(levels)
    graph = coo_matrix((np.ones(len(a)), (a, b + first_count)), shape=(size, size))
    _, components = connected_components(graph, directed=False)
    assignments = components[first_count:]
    base = assignments[0]
    # The base of the second effect is already absent from the design. Use
    # the last level as reference in each of the other components, in order.
    references = {}
    for level, component in zip(levels, assignments):
        if component != base:
            references[component] = level
    return set(references.values())


def _lagged_regress(it, parsed, depvar, clvar, match):
    ds = it.ds
    lag_terms = []
    for token in match[1].split():
        member = _LAG_MEMBER.fullmatch(token)
        if not member:
            raise Unsupported("regress grouped lags require plain continuous or factor terms")
        prefix, name = member.groups()
        var = ds.find(name)
        if var.isstr:
            raise StataError("type mismatch", 109)
        lag_terms.append(FV.Term([FV.Comp(var.name, prefix == "i", time=("L", 1))]))
    if not lag_terms or len({term.comps[0].name for term in lag_terms}) != len(lag_terms):
        raise Unsupported("regress requires distinct grouped lag terms")
    effects = FV.parse(ds, " ".join(match.groups()[1:]))
    if len(effects) != 2:
        raise Unsupported("regress requires two distinct factor effects")
    terms = lag_terms + effects
    mask = FV.complete_cases(ds, [depvar, *FV.variables(terms), clvar], row_mask(it, parsed))
    rows = np.flatnonzero(mask)
    if not len(rows):
        raise StataError("no observations", 2000)
    cols = FV.design(ds, terms, rows)
    redundant = _redundant_effect_levels(ds, rows, effects)
    for col in cols:
        if col.term is effects[1] and col.levels[0] in redundant:
            col.omitted = True
    ids = np.array([j for j, col in enumerate(cols) if not col.omitted] + [len(cols)])
    n, k = len(rows), len(ids)
    groups = cluster_codes(ds.var(clvar), rows)
    df_m, df_r = k - 1, int(groups.max())
    if n <= k or not 0 < df_m <= df_r:
        raise Unsupported("regress grouped lags with unidentified cluster inference")

    y = ds.var(depvar).data[rows]
    x = np.column_stack([col.data for col in cols if not col.omitted] + [np.ones(n)])
    norms = np.linalg.norm(x, axis=0)
    if not np.isfinite(norms).all() or np.any(norms <= 0):
        raise Unsupported("regress with a zero or unscaled design column")
    normalized = x / norms
    try:
        rank_check = np.linalg.cholesky(normalized.T @ normalized)
        if np.any(rank_check.diagonal() <= 1e-5):
            raise Unsupported("regress with poorly identified columns after reference levels")
        b, covariance, residual, count = ols_cluster(y, x, groups)
        joint = b[:-1] @ np.linalg.solve(covariance[:-1, :-1], b[:-1]) / df_m
    except np.linalg.LinAlgError as exc:
        raise Unsupported("regress grouped lags with a singular covariance") from exc
    if not np.isfinite(joint) or joint < 0 or not np.isfinite(covariance).all() or np.any(np.diag(covariance) <= 0):
        raise Unsupported("regress grouped lags with invalid cluster inference")
    rss = float(residual @ residual)
    tss = float(np.sum((y - y.mean()) ** 2))
    if tss <= 0:
        raise Unsupported("regress grouped lags with a constant outcome")
    r2 = 1 - rss / tss
    rmse = float(np.sqrt(rss / (n - k)))
    rmse_string = rmse_text(rmse)
    se = np.sqrt(np.diag(covariance))
    stat = b / se
    span = SS.t.ppf(.975, df_r) * se
    stats = [None] * (len(cols) + 1)
    for j, result in zip(ids, zip(b, se, stat, 2 * SS.t.sf(np.abs(stat), df_r), b - span, b + span)):
        stats[j] = result
    width = max(12, len(depvar), *(len(col.term.comps[0].name if col.term.comps[0].factor
                                      else col.term.comps[0].var) for col in cols))
    if width > 32:
        raise Unsupported("regress grouped lags with a coefficient heading wider than 32 characters")

    display_rows(it, cols, namew=width, legacy=True, time_labels=True)
    for col in cols:
        if col.omitted:
            it.print(f"note: {col.name} omitted because of collinearity")
    it.print("")
    for title, label, value in (
        ("Linear regression", "Number of obs", f"{n:,}"),
        ("", f"F({df_m}, {df_r})", f"{joint:.2f}"),
        ("", "Prob > F", f"{SS.f.sf(joint, df_m, df_r):.4f}"),
        ("", "R-squared", f"{r2:.4f}"),
        ("", "Root MSE", rmse_string),
    ):
        it.print(_hdr(title, label, value))
    it.print("")
    it.print(f"(Std. Err. adjusted for {count:,} clusters in {clvar})".rjust(width + NUMW))
    print_table(it, depvar, cols, stats[:-1], stats[-1], "Robust",
                legacy=True, time_labels=True, namew=width)

    full_b = np.zeros(len(stats))
    full_b[ids] = b
    full_covariance = np.zeros((len(stats), len(stats)))
    full_covariance[np.ix_(ids, ids)] = covariance
    it.e = {"cmd": "regress", "depvar": depvar, "N": float(n), "r2": r2,
            "r2_a": 1 - (1 - r2) * (n - 1) / (n - k), "rmse": rmse, "F": float(joint),
            "df_r": float(df_r), "df_m": float(df_m), "rss": rss, "mss": tss - rss,
            "vce": "cluster", "vcetype": "Robust", "N_clust": float(count), "clustvar": clvar,
            "_b": full_b, "V": full_covariance, "_colnames": [col.name for col in cols] + ["_cons"],
            "_cols": cols, "_sample": mask, "_sample_ds": ds, "_sample_epoch": ds.row_epoch,
            "_unpinned": {"ll": "grouped-lag regress log likelihood", "ll_0": "grouped-lag regress log likelihood"}}


def _noconstant(it, depvar, cols, mask, y, X):
    """OLS through the origin with the conventional covariance (A6Y1NS, 4 `reg ..., noconstant` tables).

    The sums of squares are uncentered: Total SS = sum y^2 on N df, Model df = k, Residual df = N - k,
    R-squared = 1 - RSS/TSS and Adj R-squared = 1 - (1 - R-squared) N / (N - k); F tests all k
    coefficients. No `_cons` row is printed or stored."""
    N, k = X.shape
    if any(col.omitted for col in cols) or np.linalg.matrix_rank(X) < k:
        raise Unsupported("regress, noconstant with collinear regressors (omission rule without a constant not pinned)")
    if N - k <= 0:
        raise StataError("insufficient observations", 2001)
    b, V, e = ols_plain(y, X)
    df_r = N - k
    rss = float(e @ e)
    tss = float(y @ y)
    # An exact fit leaves only rounding residue in RSS (also true of an all-zero outcome). Residuals at
    # 1e-10 of the outcome's scale are far above that residue and far below any data a log shows.
    if not rss > 1e-20 * tss:
        raise Unsupported("regress, noconstant with an exact fit (missing F and zero Root MSE not pinned by a log)")
    mss = tss - rss
    r2 = 1 - rss / tss
    r2a = 1 - (1 - r2) * N / df_r
    rmse = float(np.sqrt(rss / df_r))
    F = float(b @ np.linalg.solve(V, b) / k)
    pF = float(SS.f.sf(F, k, df_r))
    se = np.sqrt(np.diag(V))
    tcrit = SS.t.ppf(0.975, df_r)

    def row(j):
        t = b[j] / se[j]
        return (b[j], se[j], t, 2 * SS.t.sf(abs(t), df_r), b[j] - tcrit * se[j], b[j] + tcrit * se[j])

    anova(it, N, k, df_r, mss, rss, tss, F, pF, r2, r2a, rmse, df_t=N)
    print_table(it, depvar, cols, [row(j) for j in range(k)], None, None)
    ds = it.ds
    it.e = {"cmd": "regress", "depvar": depvar, "N": float(N), "r2": r2, "r2_a": r2a, "rmse": rmse,
            "F": F, "df_r": float(df_r), "df_m": float(k), "rss": rss, "mss": mss, "vce": "ols",
            "_b": b.copy(), "V": V.copy(), "_colnames": [c.name for c in cols], "_cols": cols,
            "_noconstant": True, "_sample": mask, "_sample_epoch": ds.row_epoch, "_sample_ds": ds,
            "ll": _gaussian_ll(N, rss),     # rss > 0 is checked above
            "_unpinned": {"ll_0": "regress, noconstant: the constant-only log likelihood is not pinned by a log"}}


@command("regress", 3)
def cmd_regress(it, rest):
    p = parse_standard(rest, using=False)
    try:
        o = opt_lookup(p.options, "Robust VCE() CLuster() NOConstant")
    except StataError as e:
        raise Unsupported(f"regress option ({e.msg})")
    noconstant = "noconstant" in o
    if noconstant and (o.keys() - {"noconstant"} or p.weight):
        raise Unsupported("regress, noconstant with weights or a vce option (only the unweighted OLS table is pinned by a log)")
    vce, clvar = _vce(o)
    pweighted = bool(p.weight) and p.weight[0] in ("pw", "pweight")
    if pweighted and vce is None:
        vce = "robust"           # K9JONG: `reg ... [pweight=w]` with no option prints the Robust table
    if p.weight and not pweighted and (p.weight[0] not in ("aw", "aweight") or vce != "cluster"):
        raise Unsupported("regress weights other than analytic weights with one-way clustering")
    if pweighted and vce != "robust":
        raise Unsupported("regress pweight without robust (only the robust form is pinned by a log)")
    ds = it.ds
    toks = p.varlist.split()
    if not toks:
        raise StataError("varlist required", 100)
    depvar = ds.find(toks[0]).name
    if ds.var(depvar).isstr:
        raise StataError("type mismatch", 109)
    if clvar is not None:
        clvar = ds.find(clvar).name
    varlist = p.varlist.split(maxsplit=1)[1] if len(toks) > 1 else ""
    grouped = _LAGGED_FACTORS.fullmatch(varlist)
    if grouped and vce == "cluster" and p.if_ == "e(sample)" and not (p.weight or p.in_ or p.exp):
        return _lagged_regress(it, p, depvar, clvar, grouped)
    terms = FV.parse(ds, " ".join(toks[1:]), slope_group=clvar if p.weight and not pweighted else None)
    if not terms:
        raise Unsupported("regress with no regressors")
    if noconstant and any(term.interaction or any(comp.factor for comp in term.comps) for term in terms):
        raise Unsupported("regress, noconstant with factor variables (not built: no scored case needs the base-level rule)")
    mask = FV.complete_cases(ds, [depvar] + FV.variables(terms) + ([clvar] if clvar else []), row_mask(it, p))
    if p.weight:
        weights = eval_expr(it, p.weight[1])
        if weights.dtype == object:
            raise StataError("type mismatch", 109)
        if np.any(weights[mask] < 0):
            raise StataError("negative weights", 402)
        mask &= (weights > 0) & (weights < M.SYSMISS)
        if pweighted and np.any(weights[mask] > M.MAXDOUBLE):
            raise Unsupported("regress pweight outside the numeric range")
    rows = np.nonzero(mask)[0]
    N = len(rows)
    if N == 0:
        raise StataError("no observations", 2000)
    cols = FV.design(ds, terms, rows)
    y = ds.var(depvar).data[rows].astype(np.float64)
    if noconstant:
        return _noconstant(it, depvar, cols, mask, y, np.column_stack([c.data for c in cols]))
    X = np.column_stack([c.data for c in cols] + [np.ones(N)])
    if p.weight and not pweighted:
        _analytic_cluster(it, depvar, terms, cols, rows, clvar, y, X, weights[rows])
        return
    if vce in ("robust", "cluster") and not p.weight:
        # The open EX9SDT Appendix log keeps the intercept and omits predictors that are all zero or all one in the
        # estimation sample (robust). The 4YXPHO log does the same for predictors that are all zero under
        # cluster(); no log shows an all-one predictor there, so that one keeps refusing at the rank check.
        constants = (0, 1) if vce == "robust" else (0,)
        for col in cols:
            if not col.term.interaction and not col.term.comps[0].factor and col.term.comps[0].time is None:
                first = col.data[0]
                col.omitted = first in constants and bool(np.all(col.data == first))
    kept = [j for j, col in enumerate(cols) if not col.omitted] + [len(cols)]
    if len(kept) < X.shape[1]:
        X = X[:, kept]
    k = X.shape[1]
    rank = np.linalg.matrix_rank(X)
    if rank < k:
        kept_cols = [cols[j] for j in kept[:-1]]
        extra = _dependent_indicators(X, kept_cols, rank) if vce == "cluster" and not p.weight else None
        if extra is None and vce in (None, "cluster") and not p.weight:
            extra = _spanned_numeric_column(X, kept_cols, rank)
        if extra is None:
            raise Unsupported("regress with collinear regressors outside the supported omission rule")
        for j in extra:
            cols[kept[j]].omitted = True
        kept = [j for j, col in enumerate(cols) if not col.omitted] + [len(cols)]
        X = X[:, [j for j in range(k) if j not in extra]]
        k = X.shape[1]
    if N - k <= 0:
        raise StataError("insufficient observations", 2001)
    if k == 1:
        raise Unsupported("regress with no retained regressors")
    df_m = k - 1
    if vce == "cluster":
        b, V, e, G = ols_cluster(y, X, cluster_codes(ds.var(clvar), rows))
        if G < 2:
            raise StataError("insufficient observations", 2001)
        df_r = G - 1                         # t and F reference: clusters minus one (9N6PBH)
        if df_m > df_r:
            raise Unsupported("regress, cluster with more regressors than clusters minus one "
                              "(F is not reported; layout not pinned)")
    elif vce == "robust" and pweighted:
        wts = weights[rows]
        b, V, e = ols_robust_pweight(y, X, wts)
        df_r = N - k
    elif vce == "robust":
        b, V, e = ols_robust(y, X)
        df_r = N - k
    else:
        b, V, e = ols_plain(y, X)
        df_r = N - k
    if pweighted:
        # Weights scaled to total N: K9JONG stores e(rss) = e(rmse)^2 * e(df_r) where the weight
        # total differs from N (log l.15344 block), and AZEOHU's Root MSE uses the same scaling.
        wn = wts * (N / float(np.sum(wts)))
        rss = float(np.sum(wn * e * e))
        tss = float(np.sum(wn * (y - np.sum(wn * y) / N) ** 2))
    else:
        rss = float(e @ e)
        tss = float(np.sum((y - y.mean()) ** 2))
    r2 = 1 - rss / tss
    r2a = 1 - (1 - r2) * (N - 1) / (N - k)
    rmse = float(np.sqrt(rss / (N - k)))
    bs = b[:-1]
    rank = covariance_rank(V, f"regress, vce({vce})") if vce is not None else k
    if rank < k:
        # A singular robust covariance (EX9SDT log l.3936: a regressor whose nonzero rows all fit exactly) prints
        # F(rank - 1, df_r) and Prob > F as missing, as in the R7RYIV analytic-weight clustered fits.
        if rank < 2:
            raise Unsupported(f"regress, vce({vce}) with covariance rank below two")
        df_m, F, pF = rank - 1, M.SYSMISS, M.SYSMISS
    else:
        F = float(bs @ np.linalg.solve(V[:-1, :-1], bs) / df_m)
        pF = float(SS.f.sf(F, df_m, df_r))
    se = np.sqrt(np.diag(V))
    tcrit = SS.t.ppf(0.975, df_r)

    def row(j):
        t = b[j] / se[j]
        return (b[j], se[j], t, 2 * SS.t.sf(abs(t), df_r), b[j] - tcrit * se[j], b[j] + tcrit * se[j])

    if vce is None:
        for col in cols:
            if col.omitted:
                it.print_wrapped(f"note: {col.name} omitted because of collinearity.")
        anova(it, N, df_m, df_r, tss - rss, rss, tss, F, pF, r2, r2a, rmse)
        stats = [None] * (len(cols) + 1)
        for fitted_index, table_index in enumerate(kept):
            stats[table_index] = row(fitted_index)
        print_table(it, depvar, cols, stats[:-1], stats[-1], None)
        if k < len(stats):
            # Keep the stored coefficient and covariance indices aligned with the table.
            full_b = np.zeros(len(stats))
            full_b[kept] = b
            full_V = np.zeros((len(stats), len(stats)))
            full_V[np.ix_(kept, kept)] = V
            b, V = full_b, full_V
        it.e = {"cmd": "regress", "depvar": depvar, "N": float(N), "r2": r2, "r2_a": r2a, "rmse": rmse,
                "F": F, "df_r": float(df_r), "df_m": float(df_m), "rss": rss, "mss": tss - rss, "vce": "ols",
                "_b": b.copy(), "V": V.copy(), "_colnames": [c.name for c in cols] + ["_cons"], "_cols": cols, "_sample": mask, "_sample_epoch": ds.row_epoch, "_sample_ds": ds}
        it.e.update(_log_likelihood(N, rss, tss))
        return
    if pweighted:
        it.print(f"(sum of wgt is {float(np.sum(wts)):12.4e})")
    for col in cols:
        if col.omitted:
            it.print_wrapped(f"note: {col.name} omitted because of collinearity.")
    it.print("")
    it.print(_hdr("Linear regression", "Number of obs", f"{N:,}"))
    singular = rank < k
    it.print(_hdr("", f"F({df_m}, {df_r})", "." if singular else f"{F:.2f}"))
    it.print(_hdr("", "Prob > F", "." if singular else f"{pF:.4f}"))
    it.print(_hdr("", "R-squared", f"{r2:.4f}"))
    it.print(_hdr("", "Root MSE", rmse_text(rmse)))
    it.print("")
    if vce == "cluster":
        # Right-aligned to the table's width (9N6PBH: 82-, 84- and 89-column tables).
        tw = name_width(it, cols, depvar=depvar) + NUMW
        it.print(f"(Std. err. adjusted for {G:,} clusters in {clvar})".rjust(tw))
    stats = [None] * (len(cols) + 1)
    for fitted_index, table_index in enumerate(kept):
        stats[table_index] = row(fitted_index)
    print_table(it, depvar, cols, stats[:-1], stats[-1], "Robust")

    if k < len(stats):
        # Keep the stored coefficient and covariance indices aligned with the table.
        full_b = np.zeros(len(stats))
        full_b[kept] = b
        full_V = np.zeros((len(stats), len(stats)))
        full_V[np.ix_(kept, kept)] = V
        b, V = full_b, full_V
    names = [c.name for c in cols] + ["_cons"]
    it.e = {"cmd": "regress", "depvar": depvar, "N": float(N), "r2": r2, "r2_a": r2a, "rmse": rmse,
            "F": F, "df_r": float(df_r), "df_m": float(df_m), "rss": rss, "mss": tss - rss, "vce": vce,
            "vcetype": "Robust", "_b": b.copy(), "V": V.copy(), "_colnames": names, "_cols": cols, "_sample": mask, "_sample_epoch": ds.row_epoch, "_sample_ds": ds}
    if singular:
        it.e["rank"] = float(rank)
    if pweighted:
        it.e["wtype"] = "pweight"
    it.e.update(_log_likelihood(N, rss, tss))
    if vce == "cluster":
        it.e.update({"N_clust": float(G), "clustvar": clvar})
        if all(not term.interaction and term.comps[0].factor and term.comps[0].base is None
               for term in terms):
            # Unweighted, additive i.var fits reach this path. Positions are
            # zero-based over the non-constant rows with the bases inserted.
            # _cons stays last and is excluded from these positions. The fitted
            # arrays keep their original indices, and store can share the tuple.
            shown = FV.with_base_levels(ds, terms, rows, cols)
            it.e["_factor_references"] = tuple((index, col.name) for index, col in enumerate(shown) if col.base)


def _testparm_targets(it, e, rest):
    """Coefficient names testparm constrains, in model order.

    Plain variable names (3EDO2Y) or factor terms `i.a`, `i.a#i.b` (9N6PBH), which select every
    shown (non-base) column of the matching model term."""
    out = []
    for tok in rest.split():
        if not any(ch in tok for ch in ".#"):
            for v in it.ds.expand_varlist([tok]):
                if v not in e["_colnames"] and f"o.{v}" not in e["_colnames"]:
                    raise StataError(f"variable {v} not found in the model", 111)  # wording not pinned; stops the run
                out.append(v)
            continue
        if "##" in tok or any(ch in tok for ch in "()[]"):
            raise Unsupported(f"testparm {tok} (layout not seen in a log)")
        want = []
        for part in tok.split("#"):
            m = re.fullmatch(r"i\.(\w+)", part)
            if not m:
                raise Unsupported(f"testparm term {part} (only i.var and i.var#i.var are pinned by a log)")
            want.append(it.ds.find(m.group(1)).name)
        hit = [c.name for c in e.get("_cols", [])
               if [x.var for x in c.term.comps] == want and all(x.factor for x in c.term.comps)]
        if not hit:
            raise Unsupported(f"testparm {tok} matching no model term (message not pinned)")
        out.extend(hit)
    return out


@command("testparm", 5)
def cmd_testparm(it, rest):
    if "," in rest:
        raise Unsupported("testparm with options (layout not seen in an open-list log)")
    e = it.e
    if not e:
        raise StataError("last estimates not found", 301)
    estimator = e.get("cmd")
    if estimator not in ("regress", "xtpcse") or "_b" not in e:
        raise Unsupported(f"testparm after {estimator} (supported after regress or xtpcse)")
    if e.get("wtype"):
        raise Unsupported("testparm after analytic-weight regress")
    names = list(dict.fromkeys(_testparm_targets(it, e, rest)))
    if not names:
        raise StataError("varlist required", 100)
    require_identified_coefficients(e, names)
    for name in names:
        if name not in e["_colnames"]:
            raise StataError(f"variable {name} not found in the model", 111)
    idx = [e["_colnames"].index(v) for v in names]
    q = len(idx)
    b = e["_b"][idx]
    Vs = e["V"][np.ix_(idx, idx)]
    try:
        chi2 = float(b @ np.linalg.solve(Vs, b))
    except np.linalg.LinAlgError as exc:
        raise Unsupported("testparm with a singular constraint covariance") from exc
    if not np.isfinite(chi2) or chi2 < 0:
        raise Unsupported("testparm with an invalid Wald statistic")

    it.print("")
    for i, v in enumerate(names, 1):
        print_constraint(it, i, f"{v} = 0")
    it.print("")
    if estimator == "xtpcse":
        p = float(SS.chi2.sf(chi2, q))
        it.print(f"           chi2({q:3d}) ={chi2:8.2f}")
        it.print(f"         Prob > chi2 ={p:10.4f}")
        it.r = {"chi2": chi2, "p": p, "df": float(q), "drop": 0.0}
    else:
        df_r = int(e["df_r"])
        F = chi2 / q
        p = float(SS.f.sf(F, q, df_r))
        it.print(f"       F({q:3d},{df_r:6d}) ={F:8.2f}")
        it.print(f"            Prob > F ={p:10.4f}")
        it.r = {"F": F, "p": p, "df": float(q), "df_r": float(df_r), "drop": 0.0}


def _lincom_terms(expr):
    """Names with signs +1/-1 from `term ((+|-) term)*`, term = [+|-] (name | ( expr )); None for anything else."""
    toks = re.findall(r"\w+|[-+()]|\S", expr)
    pos = 0

    def parse_expr(sign):
        nonlocal pos
        out = parse_term(sign)
        while out is not None and pos < len(toks) and toks[pos] in "+-":
            op = toks[pos]
            pos += 1
            nxt = parse_term(sign if op == "+" else -sign)
            out = None if nxt is None else out + nxt
        return out

    def parse_term(sign):
        nonlocal pos
        if pos < len(toks) and toks[pos] in ("+", "-"):
            sign = -sign if toks[pos] == "-" else sign
            pos += 1
        if pos >= len(toks):
            return None
        t = toks[pos]
        pos += 1
        if t == "(":
            inner = parse_expr(sign)
            if inner is None or pos >= len(toks) or toks[pos] != ")":
                return None
            pos += 1
            return inner
        if re.fullmatch(r"[A-Za-z_]\w*", t):
            return [(float(sign), t)]
        return None

    if not toks:
        return None
    out = parse_expr(1)
    return out if out is not None and pos == len(toks) else None


def _lincom_coefficient(it, e, name):
    """The coefficient a lincom name that is not exactly a coefficient stands for.

    The model's names come first: a name that begins exactly one coefficient name stands for it, even when the data
    hold a variable of that very name. YVFD9A Covidrisk_appendix (do l.2730, three blocks): after a fit on a longer
    variant of a name (as if `aXk_sub`), `lincom (a + aXk) - ...` prints the longer name in its constraint while the
    dataset also holds the short one (`aXk`). margins dydx() resolves the same way (H0TT9U). Two or more coefficient names, or
    a factor or interaction name, are refused (no log shows the message); with `varabbrev` off, no prefix is taken.
    No coefficient begins with it: the variable it names or abbreviates in the data, as before.
    """
    hits = [c for c in e["_colnames"] if c.startswith(name)]
    if hits and it.ds.varabbrev:
        if len(hits) > 1 or not re.fullmatch(r"[A-Za-z_]\w*", hits[0]) or hits[0] == "_cons":
            raise Unsupported(f"lincom of {name}: it begins more than one model name or a factor name "
                              "(message not pinned)")
        return hits[0]
    found = it.ds.find(name).name
    if found not in e["_colnames"]:
        raise Unsupported(f"lincom of {found}, not a coefficient (message not pinned)")
    return found


@command("lincom", 3)
def cmd_lincom(it, rest):
    """lincom of coefficient names joined by + and -, with parentheses (9N6PBH: `lincom a-b` after reg, cl();
    YVFD9A Covidrisk_appendix do l.114: two parenthesized groups joined by - after reg, robust).

    Estimate c'b, standard error sqrt(c'Vc), t on e(df_r). The ( 1) line lists the non-zero terms of c in e(b)
    order, not as typed: `lincom (a + ab) - (c + cb)` prints `a - c + ab - cb` when e(b) is a, c, ab, cb
    (YVFD9A log line for do l.114); census 11-27, the shown order follows
    the coefficient table in 201 of 210 echoes where both could be read, and a first negative term prints as
    `- name` (1,189 constraint lines). A net multiplier other than 1 or -1 (`a + a`, `2*a`), a combination that
    cancels to nothing, constants, `_b[]`, equations and options are refused until a log shows them."""
    e = it.e
    if not e:
        raise StataError("last estimates not found", 301)
    if e.get("cmd") != "regress" or "_b" not in e:
        if e.get("_collinear"):
            expr, _ = rest.split(",", 1) if "," in rest else (rest, "")
            expr = re.sub(r"/\*.*?\*/", "", expr)
            require_identified_coefficients(e, re.findall(r"[A-Za-z0-9_.#]+", expr))
        raise Unsupported(f"lincom after {e.get('cmd')} (only after regress is pinned by a log)")
    if e.get("wtype"):
        raise Unsupported("lincom after analytic-weight regress")
    expr = re.sub(r"/\*.*?\*/", "", rest).strip()
    signed = _lincom_terms(expr) if "," not in expr else None
    if signed is None:
        raise Unsupported(f"lincom {expr} (only sums and differences of coefficient names are pinned)")
    c = np.zeros(len(e["_colnames"]))
    for sign, name in signed:
        if name not in e["_colnames"]:
            name = _lincom_coefficient(it, e, name)
        c[e["_colnames"].index(name)] += sign
    if not np.any(c) or any(v not in (0.0, 1.0, -1.0) for v in c):
        raise Unsupported(f"lincom {expr} (a net multiplier other than 1 or -1 is not pinned)")
    shown = [("-" if v < 0 else "+", nm) for v, nm in zip(c, e["_colnames"]) if v]
    est = float(c @ e["_b"])
    se = float(np.sqrt(c @ e["V"] @ c))
    df_r = e["df_r"]
    t = est / se
    p = float(2 * SS.t.sf(abs(t), df_r))
    tc = SS.t.ppf(0.975, df_r)
    lo, hi = est - tc * se, est + tc * se
    text = ("- " if shown[0][0] == "-" else "") + shown[0][1] + "".join(f" {sg} {nm}" for sg, nm in shown[1:])
    w = 12                                   # the dependent variable is abbreviated, never widened (9N6PBH)
    it.print("")
    print_constraint(it, 1, f"{text} = 0")
    it.print("")
    it.print("-" * (w + NUMW))
    depvar = abbrev(e['depvar'], w, names=memory_names(it))
    it.print(f"{depvar:>{w}} | Coefficient  Std. err.      t    P>|t|     [95% conf. interval]")
    it.print("-" * (w + 1) + "+" + "-" * (NUMW - 2))
    it.print(coef_line("(1)", False, est, se, t, p, lo, hi, namew=w))
    it.print("-" * (w + NUMW))
    it.r = {"estimate": est, "se": se, "t": t, "p": p, "lb": lo, "ub": hi, "df": float(df_r), "level": 95.0}
