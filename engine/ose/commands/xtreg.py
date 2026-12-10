"""xtreg: panel random-effects GLS (the default estimator, or `re`) and the within estimator (`fe`).

Every number printed here is recorded in docs/estimators/xtreg.md with its formula, source and the
independent check. The random-effects layout and digits come from the authors' log of open-list package 5T2U2K
(Replication.log: one `xtreg` block, 6,290 observations in 1,792 groups, 1 to 4 per group). The within layout
and digits come from open-list package H0TT9U (Dominicanlog.log, Table A1: five `xtreg, fe vce(cluster idd)`
blocks, 3,250 observations in 325 balanced groups).
Open-list package 3ZVRIQ pins the stored coefficient column of a quiet unclustered within fit.
Open-list package HWMZII pins panel-clustered random-effects inference and first-order panel lags.
Not built, so raised as Unsupported: be, mle, pa, sa, wls, theta, weights, level(), small-sample options,
an `if` or `in` that leaves the panel empty, no panel key, a printed unclustered `fe` fit,
variance options other than clustering on the panel variable, and for random effects collinear regressors
and rank-deficient cluster covariance.
"""
import re

import numpy as np
from scipy import stats as SS

from .. import fvars as FV
from .. import missing as M
from ..errors import StataError, Unsupported
from ..fmt import gnum
from ..interp import command
from ..syntax import opt_lookup, parse_standard
from ..table import NUMW, _legacy_coef_number, abbrev, name_width, print_table
from .data import row_mask
from .regress import _gaussian_ll, cluster_scores
from .tsset import _integer_key

LEFT = 48          # header: left block, an 18-wide label, "=", an 11-wide value (same as regress)
RANK_TOL = 1e-10   # relative numerical floor for within variation and for random-effects cluster scores


def _hdr(left, label, value):
    return f"{left:<{LEFT}}{label:<18}={value:>11}"


def _rank(a):
    """Numerical rank of a matrix whose columns are first scaled to unit largest entry."""
    scale = np.abs(a).max(axis=0)
    scale[scale == 0] = 1.0
    sv = np.linalg.svd(a / scale, compute_uv=False)
    return int(np.count_nonzero(sv > sv[0] * max(a.shape) * np.finfo(float).eps)) if sv[0] > 0 else 0


def _group_means(a, codes, counts):
    if a.ndim == 1:
        return np.bincount(codes, weights=a, minlength=len(counts)) / counts
    return np.column_stack([np.bincount(codes, weights=a[:, j], minlength=len(counts)) / counts
                            for j in range(a.shape[1])])


def fit_random_effects(x, y, codes, *, clustered=False):
    """Swamy-Arora random-effects GLS for an unbalanced panel. See docs/estimators/xtreg.md.

    x: N x K regressors without the constant; y: N; codes: integer group code per row (0..n-1).
    Returns a dict with b (K slopes, then the constant), V, the variance components, R-squared values."""
    n_obs, k = x.shape
    counts = np.bincount(codes).astype(float)
    n = len(counts)
    xbar, ybar = _group_means(x, codes, counts), _group_means(y, codes, counts)
    xw, yw = x - xbar[codes], y - ybar[codes]

    # Within regression: sigma_e^2 = RSS_w / (N - n - r_w), r_w = columns that vary within groups.
    raw = np.abs(x).max(axis=0)
    raw[raw == 0] = 1.0
    varies = np.abs(xw).max(axis=0) > RANK_TOL * raw
    r_w = _rank(xw[:, varies]) if varies.any() else 0
    if n_obs - n - r_w <= 0:
        raise StataError("insufficient observations", 2001)
    if r_w:
        bw = np.linalg.lstsq(xw[:, varies], yw, rcond=None)[0]
        rss_w = float(np.sum((yw - xw[:, varies] @ bw) ** 2))
    else:
        rss_w = float(yw @ yw)
    s2_e = rss_w / (n_obs - n - r_w)

    # Between regression on group means with a constant: sigma_B^2 = RSS_B / (n - r_B).
    zb = np.column_stack([xbar, np.ones(n)])
    r_b = _rank(zb)
    if n - r_b <= 0:
        raise StataError("insufficient observations", 2001)
    bb = np.linalg.lstsq(zb, ybar, rcond=None)[0]
    s2_b = float(np.sum((ybar - zb @ bb) ** 2)) / (n - r_b)

    # sigma_u^2 = sigma_B^2 - sigma_e^2 / T_h, T_h the harmonic mean of the group sizes.
    t_h = n / float(np.sum(1.0 / counts))
    s2_u = s2_b - s2_e / t_h
    if not s2_u > 0:
        raise Unsupported("xtreg with a non-positive estimate of the variance of u_i (layout not pinned)")

    # Quasi-demeaning: theta_i = 1 - sqrt(s2_e / (T_i s2_u + s2_e)); OLS of y - theta ybar on z - theta zbar.
    theta = 1.0 - np.sqrt(s2_e / (counts * s2_u + s2_e))
    z = np.column_stack([x, np.ones(n_obs)])
    zbar = _group_means(z, codes, counts)
    zs = z - theta[codes][:, None] * zbar[codes]
    ys = y - theta[codes] * ybar[codes]
    if _rank(zs) < z.shape[1]:
        raise Unsupported("xtreg with collinear regressors (omission note not seen in an open-list log)")
    q, r = np.linalg.qr(zs)
    b = np.linalg.solve(r, q.T @ ys)
    resid = ys - zs @ b
    r_inv = np.linalg.inv(r)
    bread = r_inv @ r_inv.T
    n_coef = z.shape[1]
    if clustered:
        # One transformed score per panel. The scores sum to zero at the GLS solution.
        if n <= n_coef or not np.any(resid):
            raise Unsupported("xtreg, re with rank-deficient panel-clustered covariance")
        scores = cluster_scores(zs, resid, codes, n)
        # Scale by the design, so a zero score column cannot amplify cancellation noise.
        scaled_scores = scores / np.linalg.norm(zs, axis=0)
        rank = np.linalg.matrix_rank(scaled_scores, tol=RANK_TOL * np.linalg.norm(resid))
        if rank < n_coef:
            raise Unsupported("xtreg, re with rank-deficient panel-clustered covariance")
        influence = scores @ bread
        scale = n / (n - 1) * (n_obs - 1) / (n_obs - n_coef)
        V = scale * (influence.T @ influence)
    else:
        V = float(resid @ resid) / (n_obs - n_coef) * bread

    xb = z @ b
    xb_bar = _group_means(xb, codes, counts)

    def r2(u, v):
        if u.std() == 0 or v.std() == 0:
            raise Unsupported("xtreg R-squared with a constant series (layout not pinned)")
        return float(np.corrcoef(u, v)[0, 1] ** 2)

    slopes = b[:-1]
    chi2 = float(slopes @ np.linalg.solve(V[:-1, :-1], slopes))
    return {"b": b, "V": V, "sigma_u": float(np.sqrt(s2_u)), "sigma_e": float(np.sqrt(s2_e)),
            "rho": s2_u / (s2_u + s2_e), "chi2": chi2, "df_m": k, "n_groups": n,
            "counts": counts, "r2_within": r2(yw, xb - xb_bar[codes]), "r2_between": r2(ybar, xb_bar),
            "r2_overall": r2(y, xb)}


def _print_header(it, panel, n_obs, fit):
    counts = fit["counts"]
    chi2 = fit["chi2"]
    it.print("")
    it.print(_hdr("Random-effects GLS regression", "Number of obs", f"{n_obs:,}"))
    it.print(_hdr(f"Group variable: {abbrev(panel, 12)}", "Number of groups", f"{fit['n_groups']:,}"))
    it.print("")
    it.print(f"{'R-squared:':<{LEFT}}Obs per group:")
    it.print(_hdr(f"     Within  = {fit['r2_within']:.4f}", f"{'min':>17} ", f"{int(counts.min())}"))
    it.print(_hdr(f"     Between = {fit['r2_between']:.4f}", f"{'avg':>17} ", f"{n_obs / len(counts):.1f}"))
    it.print(_hdr(f"     Overall = {fit['r2_overall']:.4f}", f"{'max':>17} ", f"{int(counts.max())}"))
    it.print("")
    it.print(_hdr("", f"Wald chi2({fit['df_m']})", f"{chi2:.2f}"))
    it.print(_hdr("corr(u_i, X) = 0 (assumed)", "Prob > chi2", f"{SS.chi2.sf(chi2, fit['df_m']):.4f}"))
    it.print("")


COLLINEAR_TOL = 1e-9    # a within-demeaned column whose part outside the earlier kept columns is this small is omitted
NOISE_TOL = 1e-6        # a standard error this small, in the unit of the coefficient, is rounding noise
FE_WIDE_MARGIN = 2      # H0TT9U shows an 84-column table in an 86-column line (table.name_width: 6 elsewhere)


def omit_collinear(xw, scale):
    """Columns of the within-demeaned design that Stata keeps, in varlist order.

    A column is omitted when what is left of it after projecting out the earlier kept columns is smaller than
    COLLINEAR_TOL times its size before demeaning (`scale`: its norm around the overall mean). Returns the keep
    mask and the ratio per column. Constant columns and columns constant within panels have a zero ratio."""
    keep = np.zeros(xw.shape[1], dtype=bool)
    ratios = np.zeros(xw.shape[1])
    basis = []
    for j in range(xw.shape[1]):
        v = xw[:, j].copy()
        for _ in range(2):
            for q in basis:
                v -= q * (q @ v)
        size = float(np.linalg.norm(v))
        ratios[j] = size / scale[j] if scale[j] > 0 else 0.0
        if ratios[j] > COLLINEAR_TOL:
            keep[j] = True
            basis.append(v / size)
    return keep, ratios


RANK_HI, RANK_LO = 1e-8, 1e-13   # relative singular values of the cluster scores: a rank is only trusted when both agree


def _score_rank(scores, expected):
    """Rank of the clustered covariance, from the rank of its cluster scores (covariance = bread * S'S * bread).

    Each score column is scaled to unit length, unless it is far below the size `expected` for a regressor with
    a real residual (a coefficient fitted to nothing has scores that are rounding noise, which scaling must not
    inflate). Returns the rank at RANK_HI, the rank at RANK_LO and the singular values around the RANK_HI cut.
    Scores are used rather than the covariance because squaring the condition number hides the gap."""
    size = np.maximum(np.linalg.norm(scores, axis=0), 1e-10 * expected)
    sv = np.linalg.svd(scores / size, compute_uv=False)
    sv = sv / sv[0] if sv[0] > 0 else sv
    hi, lo = int(np.count_nonzero(sv > RANK_HI)), int(np.count_nonzero(sv > RANK_LO))
    return hi, lo, (float(sv[hi - 1]) if hi else None, float(sv[hi]) if hi < len(sv) else None)


def fit_within(x, y, codes, *, clustered=True):
    """Within estimator with panel-clustered or conventional covariance. See docs/estimators/xtreg.md.

    x: N x K regressors without the constant, in varlist order; y: N; codes: integer panel code per row.
    Columns the earlier columns explain are omitted. Returns a dict; b and V are over the kept columns
    (`keep`), slopes first, the constant last."""
    n_obs = len(y)
    counts = np.bincount(codes).astype(float)
    n = len(counts)
    xbar, ybar = _group_means(x, codes, counts), _group_means(y, codes, counts)
    xw, yw = x - xbar[codes], y - ybar[codes]
    scale = np.linalg.norm(x - x.mean(axis=0), axis=0)
    keep, ratios = omit_collinear(xw, scale)
    k = int(keep.sum())
    if k == 0:
        raise Unsupported("xtreg, fe with every regressor omitted (layout not pinned)")
    df_resid = n_obs - n - k
    if n < 2 or df_resid <= 0:
        raise StataError("insufficient observations", 2001)
    xk, xwk = x[:, keep], xw[:, keep]
    b = np.linalg.lstsq(xwk, yw, rcond=None)[0]
    resid = yw - xwk @ b
    rss = float(resid @ resid)

    bread = np.linalg.inv(xwk.T @ xwk)
    s2_e = rss / df_resid
    xm = xk.mean(axis=0)
    cons = float(y.mean() - xm @ b)
    scale_x = np.sqrt(np.sum(xwk ** 2, axis=0) / n_obs)
    scale_y = float(np.sqrt(float(yw @ yw) / n_obs))
    if clustered:
        # Small-sample factor for the cluster sandwich counts the constant in the fitted design.
        scores = np.zeros((n, k))
        np.add.at(scores, codes, xwk * resid[:, None])
        adjust = n / (n - 1) * (n_obs - 1) / (n_obs - k - 1)
        v_slopes = bread @ (scores.T @ scores) @ bread * adjust
        # The constant is mean(y) - xm b. Residuals sum to zero in every panel, so the constant's score is zero
        # in every cluster and only -xm b carries variance: cov(b, cons) = -V xm, var(cons) = xm V xm'.
        cov_cons = -(v_slopes @ xm)
        var_cons = float(xm @ v_slopes @ xm)
        rank, rank_lo, sv_gap = _score_rank(scores, scale_x * float(np.sqrt(rss / n_obs)) * np.sqrt(n_obs))
        df_r = n - 1
    else:
        v_slopes = s2_e * bread
        # The grand mean error is orthogonal to the within slopes.
        cov_cons = -(v_slopes @ xm)
        var_cons = float(s2_e / n_obs - xm @ cov_cons)
        rank = rank_lo = k
        sv_gap = None
        df_r = df_resid

    v = np.zeros((k + 1, k + 1))
    v[:k, :k] = v_slopes
    v[:k, k] = v[k, :k] = cov_cons
    v[k, k] = var_cons
    f_stat = float(b @ np.linalg.solve(v_slopes, b)) / k if rank == rank_lo == k and rss > 0 else None

    # Group effects u_i = mean_i(y) - mean_i(x) b - constant; sigma_u is their standard deviation (n-1).
    u = ybar - xbar[:, keep] @ b - cons
    xb = xk @ b
    xb_bar = _group_means(xb, codes, counts)
    balanced = bool(np.all(counts == counts[0]))

    def r2(a, c):
        if a.std() == 0 or c.std() == 0:
            raise Unsupported("xtreg R-squared with a constant series (layout not pinned)")
        return float(np.corrcoef(a, c)[0, 1] ** 2)

    tss_w = float(yw @ yw)
    out = {"b": np.r_[b, cons], "V": v, "keep": keep, "ratios": ratios, "rank": rank, "rank_stable": rank == rank_lo, "F": f_stat, "df_m": rank, "df_r": df_r,
           "n_groups": n, "counts": counts, "balanced": balanced, "sigma_e": float(np.sqrt(s2_e)),
           "r2_within": 1.0 - rss / tss_w if tss_w > 0 else None, "rss": rss,
           "scale_y": scale_y, "scale_x": scale_x, "sv_gap": sv_gap}
    if clustered and balanced:
        s2_u = float(u.var(ddof=1))
        out.update(sigma_u=float(np.sqrt(s2_u)), rho=s2_u / (s2_u + s2_e),
                   r2_between=r2(ybar, xb_bar), corr_u_xb=float(np.corrcoef(u[codes], xb)[0, 1]))
    if out["r2_within"] is not None and xb.std() > 0 and y.std() > 0:
        out["r2_overall"] = r2(y, xb)
    return out


def _print_header_fe(it, panel, n_obs, fit):
    counts = fit["counts"]
    f_text = "." if fit["F"] is None else f"{fit['F']:.2f}"
    p_text = "." if fit["F"] is None else f"{SS.f.sf(fit['F'], fit['df_m'], fit['n_groups'] - 1):.4f}"
    it.print("")
    it.print(_hdr("Fixed-effects (within) regression", "Number of obs", f"{n_obs:,}"))
    it.print(_hdr(f"Group variable: {abbrev(panel, 12)}", "Number of groups", f"{fit['n_groups']:,}"))
    it.print("")
    it.print(f"{'R-squared:':<{LEFT}}Obs per group:")
    it.print(_hdr(f"     Within  = {fit['r2_within']:.4f}", f"{'min':>17} ", f"{int(counts.min())}"))
    it.print(_hdr(f"     Between = {fit['r2_between']:.4f}", f"{'avg':>17} ", f"{n_obs / len(counts):.1f}"))
    it.print(_hdr(f"     Overall = {fit['r2_overall']:.4f}", f"{'max':>17} ", f"{int(counts.max())}"))
    it.print("")
    it.print(_hdr("", f"F({fit['df_m']},{fit['n_groups'] - 1})", f_text))
    it.print(_hdr(f"corr(u_i, Xb)  = {fit['corr_u_xb']:.4f}", "Prob > F", p_text))
    it.print("")


def _fe_cluster_variable(opts):
    names = []
    if "vce" in opts:
        words = str(opts["vce"]).split()
        if len(words) != 2 or not ("cluster".startswith(words[0]) and len(words[0]) >= 2):
            raise Unsupported("xtreg, fe with a variance option other than cluster clustvar")
        names.append(words[1])
    if "cluster" in opts:
        names.append(str(opts["cluster"]).strip())
    if len(set(names)) > 1:
        raise Unsupported("xtreg, fe with two different cluster variables")
    return names[0] if names else None


def _xtreg_fe(it, parsed, opts, prep):
    ds, panel, outcome, terms, mask, rows, codes, columns, x, y, rebuild, prep_unwitnessed = prep
    clvar = _fe_cluster_variable(opts)
    clustered = clvar is not None
    if clustered:
        try:
            clname = ds.find(clvar).name
        except StataError as exc:
            raise Unsupported(f"xtreg, fe vce(cluster {clvar}) ({exc.msg})") from exc
        if clname != panel:
            raise Unsupported("xtreg, fe clustered on a variable other than the panel variable (not pinned by a log)")
    elif not it.quiet:
        raise Unsupported("xtreg, fe without a cluster variance option (the F test of the panel effects is not pinned)")
    try:
        fit = fit_within(x, y, codes, clustered=clustered)
    except np.linalg.LinAlgError as exc:
        raise Unsupported("xtreg singular moment matrix") from exc
    keep, b, v = fit["keep"], fit["b"], fit["V"]
    n, g = len(rows), fit["n_groups"]
    kept = [c for c, flag in zip(columns, keep) if flag]
    for c, flag in zip(columns, keep):
        c.omitted = not flag
    se = np.sqrt(np.diag(v))
    if not (np.all(np.isfinite(b)) and np.all(np.isfinite(se))):
        raise Unsupported("xtreg coefficient or standard error outside the numeric range")

    if not it.quiet:
        # Everything below is checked only when it will be printed: a quiet fit stores its results as they are.
        slope_scale = fit["scale_y"] / fit["scale_x"]
        if np.any(se[:-1] <= NOISE_TOL * slope_scale) or se[-1] <= NOISE_TOL * fit["scale_y"]:
            raise Unsupported("xtreg, fe coefficient with no sampling variance (exactly fitted series: its digits "
                              "are rounding noise)")
        if fit["F"] is None and not fit["rank_stable"]:
            raise Unsupported("xtreg, fe with a singular cluster covariance whose rank depends on the tolerance "
                              "(the F degrees of freedom is not pinned)")
        if not fit["balanced"] or "r2_overall" not in fit or fit["r2_within"] is None:
            raise Unsupported("xtreg, fe on an unbalanced panel or with a constant series (sigma_u, between R-squared "
                              "and the group size line are not pinned)")
        df_r = fit["df_r"]
        tcrit = SS.t.ppf(0.975, df_r)
        stats = [(bj, sj, bj / sj, 2 * SS.t.sf(abs(bj / sj), df_r), bj - tcrit * sj, bj + tcrit * sj)
                 for bj, sj in zip(b, se)]
        if not np.isfinite(stats).all():
            raise Unsupported("xtreg coefficient table outside the numeric range")
        rows_stats, pos = [], 0
        for flag in keep:
            rows_stats.append(stats[pos] if flag else None)
            pos += int(flag)
        for c in columns:
            if c.omitted:
                it.print_wrapped(f"note: {c.name} omitted because of collinearity.")
        width = name_width(it, columns, depvar=outcome.name, extra=("sigma_u", "sigma_e", "rho"),
                           margin=FE_WIDE_MARGIN)
        _print_header_fe(it, panel, n, fit)
        it.print(f"(Std. err. adjusted for {g:,} clusters in {panel})".rjust(width + NUMW))
        components = [("sigma_u", gnum(fit["sigma_u"], 10)), ("sigma_e", gnum(fit["sigma_e"], 10)),
                      ("rho", gnum(fit["rho"], 10))]
        tail = [f"{label:>{width}} |{value:>11}" for label, value in components[:2]]
        tail.append(f"{'rho':>{width}} |{components[2][1]:>11}   (fraction of variance due to u_i)")
        print_table(it, outcome.name, columns, rows_stats, stats[-1], "Robust", namew=width, tail=tail,
                    number_format=_legacy_coef_number)

    # A quiet fit stores what the printed form would refuse. Those entries refuse when anything reads them
    # (`_b[]`, `e()`, matrix e(b), coefplot, margins), so the pinned coefficients stay usable.
    unpinned = {}
    slope_scale = fit["scale_y"] / fit["scale_x"]
    pos = 0
    for c, flag in zip(columns, keep):
        if flag:
            if se[pos] <= NOISE_TOL * slope_scale[pos]:
                unpinned[c.name] = "exactly fitted: its digits are rounding noise"
            pos += 1
    if se[-1] <= NOISE_TOL * fit["scale_y"]:
        unpinned["_cons"] = "exactly fitted: its digits are rounding noise"
    if prep_unwitnessed:
        for c in columns:
            if c.term.interaction and c.name not in unpinned:
                unpinned[c.name] = "cell term of a shape no log shows: Stata's base cells are unknown"
        unpinned.setdefault("_cons", "depends on the base cells of a cell term no log shows")
    if not fit["rank_stable"]:
        for key in ("df_m", "F"):
            unpinned[key] = "rank of a singular cluster covariance depends on the tolerance"

    # Panel summaries the fit did not compute (unbalanced panel, or a quiet unclustered fit) refuse when read
    # rather than read as missing, since Stata stores a number there.
    for key, name in (("sigma_u", "sigma_u"), ("rho", "rho"), ("r2_b", "r2_between"), ("r2_o", "r2_overall"),
                      ("corr", "corr_u_xb"), ("r2_w", "r2_within")):
        if fit.get(name) is None:
            unpinned[key] = "panel summary not computed for this form (no log pins it)"

    full = len(columns) + 1
    idx = [j for j, flag in enumerate(keep) if flag] + [len(columns)]
    bfull = np.zeros(full)
    vfull = np.zeros((full, full))
    bfull[idx] = b
    vfull[np.ix_(idx, idx)] = v
    names = [c.name for c in columns] + ["_cons"]
    nan = M.SYSMISS
    if clustered:
        variance = dict(vce="cluster", vcetype="Robust", N_clust=float(g), clustvar=panel, _rank_gap=fit["sv_gap"])
    else:
        variance = dict(vce="conventional", rank=float(len(idx)))
        if 0 < fit["rss"] < np.inf:
            variance["ll"] = _gaussian_ll(n, fit["rss"])
        else:
            unpinned["ll"] = "Gaussian log likelihood needs a positive, finite sum of squares"
    it.e = {"cmd": "xtreg", "model": "fe", "depvar": outcome.name, "N": float(n), "N_g": float(g),
            "df_m": float(fit["df_m"]) if fit["rank_stable"] else nan, "df_r": float(fit["df_r"]), "F": nan if fit["F"] is None else fit["F"],
            "rss": fit["rss"], "sigma_e": fit["sigma_e"],
            "sigma_u": fit.get("sigma_u", nan), "rho": fit.get("rho", nan),
            "r2_w": nan if fit["r2_within"] is None else fit["r2_within"], "r2_b": fit.get("r2_between", nan),
            "r2_o": fit.get("r2_overall", nan), "corr": fit.get("corr_u_xb", nan),
            "g_min": float(fit["counts"].min()), "g_max": float(fit["counts"].max()), "g_avg": n / g,
            **variance, "_k": len(idx) - 1,
            "_b": bfull, "V": vfull, "_colnames": names,
            "_unpinned": unpinned, "_cols": columns, "_rebuild": rebuild, "_sample": mask, "_sample_epoch": ds.row_epoch, "_sample_ds": ds}
    it.r = {}


CELL_TOKEN = re.compile(r"i\.(\w+)#i\.(\w+)")
MAIN_TOKEN = re.compile(r"i\.(\w+)")


def _fe_parts(ds, tokens):
    """Parse an `xtreg, fe` varlist token by token: [(terms, cell variables or None)] and the main-effect factors.

    A variable written twice gives two columns, as in Stata; the later one is then omitted as collinear.
    `i.A#i.B` without `##` gives one column per cell. The log that shows it (two fits, `i.A#i.B` and
    `i.C#i.A`, each with `i.A` as a main effect further along) lists every level of the
    factor that has a main effect in the varlist and every level but the lowest of the other one, so exactly that
    shape is built and any other shape of cell term is refused."""
    mains = set()
    for token in tokens:
        match = MAIN_TOKEN.fullmatch(token)
        if match:
            mains.add(ds.find(match.group(1)).name)
    parts = []
    for token in tokens:
        cells = CELL_TOKEN.fullmatch(token)
        if cells is None:
            parts.append((FV.parse(ds, token), None))
            continue
        first, second = (ds.find(name).name for name in cells.groups())
        if first == second:
            raise Unsupported(f"xtreg, fe cell term {token} crossing a factor with itself")
        witnessed = (first in mains) != (second in mains)
        parts.append(([FV.Term([FV.Comp(first, True), FV.Comp(second, True)])], (first, second, witnessed)))
    return parts, mains


def _fe_columns(ds, parts, mains, rows, *, spread=None, empty_ok=False):
    """Design columns of the parsed `xtreg, fe` varlist over the estimation rows.

    `spread` changes only the cell terms whose shape no log shows (neither factor, or both, has a main effect):
    "all" keeps every cell, "bases" drops the lowest level of both factors; None keeps the witnessed form
    (the factor without a main effect loses its lowest level) for a witnessed shape and refuses the others.
    A cell with no observation in the sample is refused unless `empty_ok` (a quiet fit): the column is then all
    zeros and is omitted as collinear; how a printed table shows it is not pinned by a log."""
    columns = []
    for terms, cells in parts:
        if cells is None:
            columns.extend(FV.design(ds, terms, rows))
            continue
        term, (first, second, witnessed) = terms[0], cells
        if not witnessed and spread is None:
            raise Unsupported(f"xtreg, fe cell term {first}#{second} (only a factor with a main effect in the "
                              "varlist crossed with one without is pinned by a log)")
        levels = []
        for var in (first, second):
            data = ds.var(var).data[rows]
            if np.any(data < 0) or np.any(data != np.floor(data)):
                raise Unsupported(f"factor variable {var} with negative or non-integer values")
            lv = np.unique(data)
            FV.refuse_one_level(var, lv)
            if witnessed:
                levels.append(lv if var in mains else lv[1:])
            else:
                levels.append(lv if spread == "all" else lv[1:])
        for a in levels[0]:
            for b in levels[1]:
                data = ((ds.var(first).data[rows] == a) & (ds.var(second).data[rows] == b)).astype(np.float64)
                if not data.any() and not empty_ok:
                    raise Unsupported(f"empty interaction cell {int(a)}.{first}#{int(b)}.{second}")
                columns.append(FV.Column(f"{int(a)}.{first}#{int(b)}.{second}", data, term, [a, b]))
    return columns


def _kept_count(x, codes):
    counts = np.bincount(codes).astype(float)
    xw = x - _group_means(x, codes, counts)[codes]
    keep, _ = omit_collinear(xw, np.linalg.norm(x - x.mean(axis=0), axis=0))
    return int(keep.sum())


def _prepare(it, parsed, fe=False, *, re_clustered=False, local_panel=None):
    """Resolve the panel, estimation sample and design columns shared by both estimators."""
    ds = it.ds
    if local_panel is None:
        declaration = ds.time_declaration
        if declaration is None or declaration.panel is None:
            raise Unsupported("xtreg without a declared panel variable (message not pinned)")
        panel_var, time = declaration.panel, declaration.time
    else:
        panel_var, time = ds.find(local_panel), None
        _integer_key(panel_var)
    panel = panel_var.name
    varlist = parsed.varlist.split()
    if len(varlist) < 2:
        raise Unsupported("xtreg requires an outcome and regressors")
    outcome = ds.find(varlist[0])
    if outcome.isstr:
        raise StataError("type mismatch", 109)
    if fe:
        parts, mains = _fe_parts(ds, varlist[1:])
        terms = [t for part, _ in parts for t in part]
    else:
        terms = FV.parse(ds, " ".join(varlist[1:]), allow_continuous_factorial=not re_clustered)
    operators = {c.time for term in terms for c in term.comps if c.time}
    if operators and not (re_clustered and operators == {("L", 1)} and time is not None):
        raise Unsupported("xtreg with time-series operators")
    base = [outcome.name, panel] + FV.variables(terms)
    mask = FV.complete_cases(ds, base, row_mask(it, parsed))
    if time is not None:
        # Whether a row with a missing time value stays in the sample is not witnessed in any open log, so such
        # a row stops the command rather than choosing one rule silently.
        if not np.array_equal(mask, FV.complete_cases(ds, base + [time.name], row_mask(it, parsed))):
            raise Unsupported("xtreg with a missing time value in the sample (sample rule not pinned)")
    rows = np.flatnonzero(mask)
    if not len(rows):
        raise StataError("no observations", 2000)
    _, codes = np.unique(panel_var.data[rows], return_inverse=True)
    if codes.max() < 1:
        raise Unsupported("xtreg with a single panel")
    quiet = it.quiet > 0
    unwitnessed = fe and any(cells is not None and not cells[2] for _, cells in parts)
    spread = "all" if unwitnessed and it.quiet else None
    columns = _fe_columns(ds, parts, mains, rows, spread=spread, empty_ok=it.quiet > 0) if fe else FV.design(ds, terms, rows)
    if not columns:
        raise Unsupported("xtreg has no estimable regressors")
    x = np.column_stack([col.data for col in columns]).astype(float)
    y = outcome.data[rows].astype(float)
    if fe:
        if unwitnessed:
            # No log shows which cells Stata keeps here. The table is not printed (quiet), and the coefficients
            # of the other regressors depend only on the span of the columns: the smallest and the largest cell
            # sets bracket whatever Stata keeps, so equal numbers of independent columns settle it.
            low = np.column_stack([c.data for c in _fe_columns(ds, parts, mains, rows, spread="bases", empty_ok=True)])
            if _kept_count(low.astype(float), codes) != _kept_count(x, codes):
                raise Unsupported("xtreg, fe cell term of an unpinned shape whose base-level cells change the "
                                  "span of the regressors")
        return (ds, panel, outcome, terms, mask, rows, codes, columns, x, y,
                lambda: _fe_columns(ds, parts, mains, rows, spread=spread, empty_ok=quiet), unwitnessed)
    return ds, panel, outcome, terms, mask, rows, codes, columns, x, y


def _re_options(opts, declaration):
    """Return the covariance choice and any panel key supplied for this fit alone."""
    if set(opts) - {"re", "i", "robust", "vce"}:
        raise Unsupported("xtreg, re variance options other than robust or vce(cluster panelvar)")
    panel = declaration.panel.name if declaration is not None and declaration.panel is not None else None
    if "i" in opts:
        group = opts["i"]
        if panel is None and not {"robust", "vce"} & opts.keys():
            if not isinstance(group, str) or not re.fullmatch(r"[A-Za-z_]\w*", group.strip(), re.ASCII):
                raise Unsupported("xtreg, re i() requires one panel variable")
            return False, group.strip()
        if not isinstance(group, str) or group.strip() != panel:
            raise Unsupported("xtreg, re i() requires the declared panel variable")
    if "robust" in opts:
        if opts["robust"] is not True or "vce" in opts:
            raise Unsupported("xtreg, re requires a single variance option")
        return True, None
    if "vce" in opts:
        words = str(opts["vce"]).split()
        if len(words) != 2 or words[0].lower() != "cluster":
            raise Unsupported("xtreg, re supports vce(cluster panelvar)")
        if words[1] != panel:
            raise Unsupported("xtreg, re vce(cluster ...) requires the declared panel variable")
        return True, None
    return False, None


@command("xtreg")
def cmd_xtreg(it, rest):
    try:
        parsed = parse_standard(rest, using=False)
        opts = opt_lookup(parsed.options, "RE FE VCE() CLuster() I() ROBUST")
    except StataError as exc:
        raise Unsupported(f"xtreg option ({exc.msg})") from exc
    if parsed.weight or parsed.exp is not None:
        raise Unsupported("xtreg supports no weights")
    if "fe" in opts:
        if "re" in opts:
            raise Unsupported("xtreg with both re and fe")
        if {"i", "noi", "robust", "norobust"} & opts.keys():
            raise Unsupported("xtreg, fe with i() or robust")
        return _xtreg_fe(it, parsed, opts, _prepare(it, parsed, fe=True))
    clustered, local_panel = _re_options(opts, it.ds.time_declaration)
    ds, panel, outcome, terms, mask, rows, codes, columns, x, y = _prepare(
        it, parsed, re_clustered=clustered, local_panel=local_panel,
    )
    try:
        fit = fit_random_effects(x, y, codes, clustered=clustered)
    except np.linalg.LinAlgError as exc:
        raise Unsupported("xtreg singular moment matrix") from exc

    b, V = fit["b"], fit["V"]
    se = np.sqrt(np.diag(V))
    if not (np.all(np.isfinite(b)) and np.all(np.isfinite(se) & (se > 0))):
        raise Unsupported("xtreg coefficient or standard error outside the numeric range")
    z_stat = b / se
    margin = SS.norm.ppf(0.975) * se
    stats = list(zip(b, se, z_stat, 2 * SS.norm.sf(np.abs(z_stat)), b - margin, b + margin))
    if not np.isfinite(stats).all():
        raise Unsupported("xtreg coefficient table outside the numeric range")

    width = name_width(it, columns, depvar=outcome.name, extra=("sigma_u", "sigma_e", "rho"),
                       time_labels=clustered)
    _print_header(it, panel, len(rows), fit)
    if clustered:
        it.print(f"(Std. err. adjusted for {fit['n_groups']:,} clusters in {panel})".rjust(width + NUMW))
    components = [("sigma_u", gnum(fit["sigma_u"], 10)), ("sigma_e", gnum(fit["sigma_e"], 10)),
                  ("rho", gnum(fit["rho"], 10))]
    tail = [f"{label:>{width}} |{value:>11}" for label, value in components[:2]]
    tail.append(f"{'rho':>{width}} |{components[2][1]:>11}   (fraction of variance due to u_i)")
    print_table(it, outcome.name, columns, stats[:-1], stats[-1], "Robust" if clustered else None, stat="z",
                namew=width, tail=tail, time_labels=clustered)

    names = [c.name for c in columns] + ["_cons"]
    it.e = {"cmd": "xtreg", "model": "re", "depvar": outcome.name, "N": float(len(rows)), "N_g": float(fit["n_groups"]),
            "sigma_u": fit["sigma_u"], "sigma_e": fit["sigma_e"], "rho": fit["rho"], "chi2": fit["chi2"],
            "df_m": float(fit["df_m"]), "r2_w": fit["r2_within"], "r2_b": fit["r2_between"],
            "r2_o": fit["r2_overall"], "g_min": float(fit["counts"].min()), "g_max": float(fit["counts"].max()),
            "g_avg": len(rows) / fit["n_groups"], "_b": b.copy(), "V": V.copy(), "_colnames": names,
            "_cols": columns, "_sample": mask, "_sample_epoch": ds.row_epoch, "_sample_ds": ds}
    if clustered:
        it.e.update(vce="cluster", vcetype="Robust", N_clust=float(fit["n_groups"]), clustvar=panel)
    it.r = {}
