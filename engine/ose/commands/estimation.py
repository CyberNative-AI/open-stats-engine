"""Estimation commands: reghdfe (linear regression absorbing fixed effects), estimates store.

Every number printed here is recorded in docs/estimators/reghdfe.md with its
formula, source and the independent check. Configurations no published log
has pinned raise Unsupported instead of printing a plausible table.
"""
from fnmatch import fnmatchcase
from typing import NamedTuple

import numpy as np
from scipy import stats as SS

from .. import fvars as FV
from .. import hdfe as H
from ..errors import StataError, Unsupported
from ..interp import command, require_identified_coefficients
from ..missing import SYSMISS
from ..syntax import opt_lookup, parse_standard
from ..table import NUMW, name_width, print_table
from .data import row_mask
from .regress import cluster_scores
from .reghdfe import AnalyticAbsorber

COLLINEAR_TOL = 1e-9
LEFT = 50


def _hdr(left, right_label, right_value):
    return f"{left:<{LEFT}}{right_label:<16}={right_value:>11}"


def _cluster_opt(o):
    if "vce" in o:
        parts = str(o["vce"]).split()
        if len(parts) in (2, 3) and "cluster".startswith(parts[0]) and len(parts[0]) >= 2:
            return parts[1:]
        raise Unsupported(f"reghdfe vce({o['vce']}) (requires one or two cluster variables)")
    if "cluster" in o:
        parts = str(o["cluster"]).split()
        if len(parts) not in (1, 2):
            raise Unsupported("reghdfe requires one or two cluster variables")
        return parts
    raise Unsupported("reghdfe without clustered standard errors (unadjusted and robust layouts not pinned yet)")


def dof_rule(dof, N, k):
    """(parameters counted in the cluster-robust VCE scaling, residual df for Root MSE and adjusted R2).

    Pinned by HNPXO1 logs (docs/estimators/reghdfe.md, "Degrees of freedom").
    With no FE nested in the cluster variable, the constant is the first FE's
    own (redundant 0) and is not counted again. With one or more nested, the
    first remaining FE gives one level to the constant and the constant is
    counted once. Root MSE and adjusted R2 count the nested FEs' levels.
    """
    df_a = sum(r[2] for r in dof)
    nested = [r for r in dof if r[3] == "*"]
    df_a_nested = sum(r[0] for r in nested)
    return df_a + k + (1 if nested else 0), N - k - df_a - df_a_nested


def _two_way_covariance(design, original_x, residual, bread, clusters, counts, correction):
    """CGM inclusion–exclusion, with clipping in the standardized coefficient basis."""
    joint = np.unique(np.column_stack(clusters), axis=0, return_inverse=True)[1].ravel()
    meats = []
    for codes, count in zip([*clusters, joint], [*counts, int(joint.max()) + 1]):
        scores = cluster_scores(design, residual, codes, count)
        meats.append(scores.T @ scores)

    covariance = bread @ (meats[0] + meats[1] - meats[2]) @ bread * correction
    # Scale the slopes with their original estimation-sample SDs. Retain the
    # intercept and its origin so the projection uses their joint covariance.
    scale = np.r_[original_x.std(axis=0, ddof=1), 1.0]
    standardized = scale[:, None] * ((covariance + covariance.T) / 2) * scale
    if not np.isfinite(standardized).all() or np.any(scale <= 0):
        raise Unsupported("two-way reghdfe covariance outside the numeric range")
    roots, vectors = np.linalg.eigh(standardized)
    tolerance = len(roots) * abs(roots).max() * np.finfo(float).eps
    if roots[0] >= -tolerance:
        raise Unsupported("two-way reghdfe without the non-positive-semidefinite adjustment")
    clipped = (vectors * roots.clip(min=0)) @ vectors.T
    if np.linalg.matrix_rank(clipped[:-1, :-1], hermitian=True) == len(scale) - 1:
        raise Unsupported("two-way reghdfe with a nonmissing joint F statistic")
    result = clipped / scale[:, None] / scale
    if not np.isfinite(result).all() or np.any(np.diag(result) <= 0):
        raise Unsupported("two-way reghdfe with a degenerate coefficient variance")
    return result


class HDFEFit(NamedTuple):
    depvar: str
    terms: list
    rows: np.ndarray
    sample: np.ndarray
    groups: list
    clusters: list
    counts: list
    cols: list
    keepj: list
    y: np.ndarray
    X: np.ndarray
    yt: np.ndarray
    Xk: np.ndarray
    b: np.ndarray
    e: np.ndarray
    xbar: np.ndarray
    cons: float


def fit_reghdfe(it, p, absvars, clvars, *, show_base=False, notes=True, tolerance=H.TOL):
    """Fit once on complete cases after singleton removal, before choosing a VCE."""
    ds = it.ds
    toks = p.varlist.split()
    if not toks:
        raise StataError("varlist required", 100)
    depvar = ds.find(toks[0]).name
    if ds.var(depvar).isstr:
        raise StataError("type mismatch", 109)
    terms = FV.parse(ds, " ".join(toks[1:]), allow_lone_slope=True)
    if not terms:
        raise Unsupported("reghdfe with no regressors")
    if show_base and any(t.interaction for t in terms):
        raise Unsupported("reghdfe allbaselevels with interactions")

    mask = FV.complete_cases(ds, [depvar] + FV.variables(terms) + absvars + clvars, row_mask(it, p))
    rows = np.nonzero(mask)[0]
    if len(rows) == 0:
        raise StataError("no observations", 2000)
    fe_raw = [H.codes(ds.var(v).data[rows]) for v in absvars]
    keep = H.drop_singletons(fe_raw)
    dropped = int(len(rows) - keep.sum())
    rows = rows[keep]
    if len(clvars) == 2 and not len(rows):
        raise StataError("no observations", 2000)
    sample = np.zeros(ds.N, dtype=bool)
    sample[rows] = True
    N = len(rows)
    groups = [H.codes(ds.var(v).data[rows]) for v in absvars]
    clusters = [H.codes(ds.var(var).data[rows]) for var in clvars]
    counts = [int(cluster.max()) + 1 for cluster in clusters]

    cols = FV.design(ds, terms, rows)
    y = ds.var(depvar).data[rows].astype(np.float64)
    X = np.column_stack([c.data for c in cols])
    Z, iters = H.Absorber(groups).partial(np.column_stack([y, X]), tolerance=tolerance)
    yt, Xt = Z[:, 0], Z[:, 1:]

    if notes:
        if dropped:
            it.print(f"(dropped {dropped} singleton observations)")
        it.print(f"(MWFE estimator converged in {iters} iterations)")

    for j, c in enumerate(cols):
        ss0 = np.sum((X[:, j] - X[:, j].mean()) ** 2)
        if ss0 == 0:
            raise Unsupported(f"regressor {c.name} constant in the sample (message not pinned yet)")
        if np.sum(Xt[:, j] ** 2) / ss0 < COLLINEAR_TOL:
            c.omitted = True
            if notes:
                it.print_wrapped(f"note: {c.note_name()} is probably collinear with the fixed effects "
                                 f"(all partialled-out values are close to zero; tol = 1.0e-09)")
    slope_cols = [c for c in cols if c.term.lone_slope]
    if slope_cols:
        # The level-specific slopes sum to x. When x is constant within an
        # absorbed group, that sum is absorbed too. Table 4 drops the last level.
        x = ds.var(slope_cols[0].term.comps[1].var).data[rows]
        for g in groups:
            _, first = np.unique(g, return_index=True)
            if np.array_equal(x, x[first[g]]):
                break
        else:
            raise Unsupported("lone slope interaction whose continuous variable varies within every absorbed effect")
        omitted = slope_cols[-1]
        omitted.omitted = True
        if notes:
            it.print_wrapped(f"note: {omitted.name} omitted because of collinearity")

    keepj = [j for j, c in enumerate(cols) if not c.omitted]
    k = len(keepj)
    if k == 0:
        raise Unsupported("reghdfe with every regressor collinear with the fixed effects")
    Xk = Xt[:, keepj]
    if np.linalg.matrix_rank(Xk) < k:
        raise Unsupported("regressors collinear with each other (omission rule not pinned yet)")

    XtX = Xk.T @ Xk
    b = np.linalg.solve(XtX, Xk.T @ yt)
    e = yt - Xk @ b
    xbar = X[:, keepj].mean(axis=0)
    cons = float(y.mean() - xbar @ b)

    return HDFEFit(depvar, terms, rows, sample, groups, clusters, counts, cols,
                   keepj, y, X, yt, Xk, b, e, xbar, cons)


@command("reghdfe", 7)
def cmd_reghdfe(it, rest):
    p = parse_standard(rest, using=False)
    weighted = p.weight is not None
    if weighted and p.weight[0] not in ("aw", "aweight"):
        raise Unsupported("reghdfe only supports analytic weights")
    try:
        o = opt_lookup(p.options, "Absorb() VCE() CLuster() allbaselevels")
    except StataError as e:  # an option we have not built is unsupported, not a user error
        raise Unsupported(f"reghdfe option ({e.msg})")
    if o.get("allbaselevels", True) is not True or "noallbaselevels" in o:
        raise Unsupported("reghdfe allbaselevels requires the bare option")
    show_base = "allbaselevels" in o
    if "absorb" not in o or o["absorb"] is True:
        raise Unsupported("reghdfe without absorb() (noabsorb)")
    absorb_text = str(o["absorb"])
    if any(ch in absorb_text for ch in "#=.(,"):
        raise Unsupported(f"reghdfe absorb({absorb_text}) (only plain variables are supported)")
    ds = it.ds
    absvars = ds.expand_varlist(absorb_text.split())
    if len(absvars) < 2:
        raise Unsupported("reghdfe absorbing one variable (output not pinned by a log yet)")
    cluster_tokens = _cluster_opt(o)
    two_way = len(cluster_tokens) == 2
    if two_way:
        if "vce" in o and "cluster" in o:
            raise Unsupported("two-way reghdfe requires either vce() or cluster()")
        if len(absvars) != 2 or show_base or not all(token.isidentifier() for token in cluster_tokens):
            raise Unsupported("two-way reghdfe requires two plain cluster and absorbed variables without allbaselevels")
    clvars = [ds.find(token).name for token in cluster_tokens]
    if two_way and (len(set(clvars)) != 2 or len(set(absvars)) != 2):
        raise Unsupported("two-way reghdfe requires distinct cluster and absorbed variables")
    clvar = clvars[0]
    if weighted:
        if (set(o) != {"absorb", "cluster"} or two_way or len(absvars) != 3
                or len(set(absvars)) != 3 or clvar != absvars[0]
                or p.if_ or p.in_ or p.exp or not p.weight[1].strip().isidentifier()):
            raise Unsupported("reghdfe analytic weights require a weight variable and three distinct absorbed "
                              "variables with clustering on the first")
        var = ds.find(p.weight[1].strip())
        if var.isstr:
            raise StataError("type mismatch", 109)
        weight_data = var.data
    toks = p.varlist.split()
    if not toks:
        raise StataError("varlist required", 100)
    depvar = ds.find(toks[0]).name
    if ds.var(depvar).isstr:
        raise StataError("type mismatch", 109)
    terms = FV.parse(ds, " ".join(toks[1:]), allow_lone_slope=not weighted)
    if not terms:
        raise Unsupported("reghdfe with no regressors")
    if show_base and any(t.interaction for t in terms):
        raise Unsupported("reghdfe allbaselevels with interactions")

    mask = FV.complete_cases(ds, [depvar] + FV.variables(terms) + absvars + clvars, row_mask(it, p))
    if weighted:
        if np.any(weight_data[mask] < 0):
            raise StataError("negative weights", 402)
        mask &= (weight_data > 0) & (weight_data < SYSMISS)
    rows = np.nonzero(mask)[0]
    if len(rows) == 0:
        raise StataError("no observations", 2000)
    fe_raw = [H.codes(ds.var(v).data[rows]) for v in absvars]
    keep = H.drop_singletons(fe_raw)
    dropped = int(len(rows) - keep.sum())
    rows = rows[keep]
    if (weighted or two_way) and not len(rows):
        raise StataError("no observations", 2000)
    sample = np.zeros(ds.N, dtype=bool)
    sample[rows] = True
    N = len(rows)
    groups = [H.codes(ds.var(v).data[rows]) for v in absvars]
    clusters = [H.codes(ds.var(var).data[rows]) for var in clvars]
    counts = [int(cluster.max()) + 1 for cluster in clusters]
    G = min(counts)

    cols = FV.design(ds, terms, rows)
    y = ds.var(depvar).data[rows].astype(np.float64)
    X = np.column_stack([c.data for c in cols])
    design = np.column_stack([y, X])
    if weighted:
        weights = weight_data[rows] / weight_data[rows].max()
        weights /= weights.mean()
        if np.any(weights == 0):
            raise Unsupported("reghdfe analytic weight ratios outside the numeric range")
        root_weights = np.sqrt(weights)
        means = np.average(design, weights=weights, axis=0)
        deviations = (design - means) * root_weights[:, None]
        original_ss = np.sum(deviations ** 2, axis=0)
        Z, iters = AnalyticAbsorber(groups, weights, root_weights).partial(design * root_weights[:, None])
    else:
        Z, iters = H.Absorber(groups).partial(design)
    yt, Xt = Z[:, 0], Z[:, 1:]

    if dropped:
        it.print(f"(dropped {dropped} singleton observations)")
    it.print(f"(MWFE estimator converged in {iters} iterations)")

    for j, c in enumerate(cols):
        ss0 = original_ss[j + 1] if weighted else np.sum((X[:, j] - X[:, j].mean()) ** 2)
        if ss0 == 0:
            raise Unsupported(f"regressor {c.name} constant in the sample (message not pinned yet)")
        if np.sum(Xt[:, j] ** 2) / ss0 < COLLINEAR_TOL:
            c.omitted = True
            it.print_wrapped(f"note: {c.note_name()} is probably collinear with the fixed effects "
                             f"(all partialled-out values are close to zero; tol = 1.0e-09)")
    slope_cols = [c for c in cols if c.term.lone_slope]
    if slope_cols:
        # The level-specific slopes sum to x. When x is constant within an
        # absorbed group, that sum is absorbed too. Table 4 drops the last level.
        x = ds.var(slope_cols[0].term.comps[1].var).data[rows]
        for g in groups:
            _, first = np.unique(g, return_index=True)
            if np.array_equal(x, x[first[g]]):
                break
        else:
            raise Unsupported("lone slope interaction whose continuous variable varies within every absorbed effect")
        omitted = slope_cols[-1]
        omitted.omitted = True
        it.print_wrapped(f"note: {omitted.name} omitted because of collinearity")

    keepj = [j for j, c in enumerate(cols) if not c.omitted]
    k = len(keepj)
    if k == 0:
        raise Unsupported("reghdfe with every regressor collinear with the fixed effects")
    if weighted and G <= k:
        raise Unsupported("analytic-weighted reghdfe with too few clusters for the joint F test")
    Xk = Xt[:, keepj]
    if np.linalg.matrix_rank(Xk) < k:
        raise Unsupported("regressors collinear with each other (omission rule not pinned yet)")

    XtX = Xk.T @ Xk
    b = np.linalg.solve(XtX, Xk.T @ yt)
    e = yt - Xk @ b
    rss = float(e @ e)
    if weighted:
        xbar = means[1:][keepj]
        cons = float(means[0] - xbar @ b)
        Xa = np.column_stack([Xk + root_weights[:, None] * xbar, root_weights])
        tss = float(original_ss[0])
    else:
        xbar = X[:, keepj].mean(axis=0)
        cons = float(y.mean() - xbar @ b)
        Xa = np.column_stack([Xk + xbar, np.ones(N)])
        tss = float(np.sum((y - y.mean()) ** 2))

    dof = H.absorbed_dof_clustered(groups, clusters)
    df_a = sum(r[2] for r in dof)
    K_vce, df_res = dof_rule(dof, N, k)
    if N - K_vce <= 0 or df_res <= 0 or G < 2:
        raise StataError("insufficient observations", 2001)

    bread = np.linalg.inv(Xa.T @ Xa)
    q = (N - 1) / (N - K_vce) * G / (G - 1)
    if two_way:
        if k != len(cols) or G <= k:
            raise Unsupported("two-way reghdfe with omitted slopes or too few clusters for the joint F test")
        V = _two_way_covariance(Xa, X[:, keepj], e, bread, clusters, counts, q)
    else:
        scores = cluster_scores(Xa, e, clusters[0], G)
        V = bread @ (scores.T @ scores) @ bread * q
    if weighted and (not np.isfinite(V).all() or np.any(np.diag(V) <= 0)
                     or np.linalg.matrix_rank(V[:k, :k], hermitian=True) < k):
        raise Unsupported("analytic-weighted reghdfe with a degenerate clustered covariance")
    se = np.sqrt(np.diag(V))
    bb = np.r_[b, cons]
    df_r = G - 1
    tcrit = SS.t.ppf(0.975, df_r)

    def row(j):
        t = bb[j] / se[j]
        pv = 2 * SS.t.sf(abs(t), df_r)
        return (bb[j], se[j], t, pv, bb[j] - tcrit * se[j], bb[j] + tcrit * se[j])

    if two_way:
        F = float("nan")
        f_display = p_display = "."
        it.print("Warning: VCV matrix was non-positive semi-definite; "
                 "adjustment from Cameron, Gelbach & Miller applied.")
        it.print("warning: missing F statistic; dropped variables due to collinearity or too few clusters")
    else:
        F = float(b @ np.linalg.solve(V[:k, :k], b) / k)
        f_display = f"{F:.2f}"
        p_display = f"{SS.f.sf(F, k, df_r):.4f}"
    r2 = 1 - rss / tss
    r2w = 1 - rss / float(yt @ yt)
    rmse = np.sqrt(rss / df_res)
    r2a = 1 - (rss / df_res) / (tss / (N - 1))

    it.print("")
    cluster_labels = [f"Number of clusters ({name})" for name in clvars]
    cluster_headers = [f"{label:<28} ={count:>11,}" for label, count in zip(cluster_labels, counts)]
    it.print(_hdr("HDFE Linear regression", "Number of obs", f"{N:,}"))
    it.print(_hdr(f"Absorbing {len(absvars)} HDFE groups", f"F({k:4d},{df_r:7d})", f_display))
    it.print(_hdr("Statistics robust to heteroskedasticity", "Prob > F", p_display))
    it.print(_hdr("", "R-squared", f"{r2:.4f}"))
    it.print(_hdr("", "Adj R-squared", f"{r2a:.4f}"))
    it.print(_hdr(cluster_headers[0] if two_way else "", "Within R-sq.", f"{r2w:.4f}"))
    it.print(_hdr(cluster_headers[-1], "Root MSE", f"{rmse:.4f}"))
    it.print("")
    if two_way:
        legacy_width = name_width(it, cols, depvar=depvar, legacy=True)
        it.print(f"(Std. Err. adjusted for {G:,} clusters in {' '.join(clvars)})".rjust(legacy_width + NUMW))
    else:
        it.print(f"(Std. err. adjusted for {G:,} clusters in {clvar})".rjust(78))

    stats_rows = []
    pos = 0
    for c in cols:
        if c.omitted:
            stats_rows.append(None)
        else:
            stats_rows.append(row(pos))
            pos += 1
    shown = cols
    if show_base:
        shown = FV.with_base_levels(ds, terms, rows, cols)
        fitted_stats = dict(zip(cols, stats_rows))
        stats_rows = [fitted_stats.get(c) for c in shown]
    print_table(it, depvar, shown, stats_rows, row(k), "Robust",
                legacy=two_way, namew=legacy_width if two_way else None)

    it.print("")
    it.print("Absorbed degrees of freedom:")
    it.print("-" * 53 + "+")
    it.print(" Absorbed FE | Categories  - Redundant  = Num. Coefs |")
    it.print("-" * 13 + "+" + "-" * 39 + "|")
    for v, (n, red, nc, mark) in zip(absvars, dof):
        if len(v) > 12:
            raise Unsupported(f"absorbed variable name {v} longer than 12 characters")
        it.print(f"{v:>12} |{n:>10}{red:>12}{nc:>12}{' ' * 4}{mark or ' '}|")
    it.print("-" * 53 + "+")
    if any(r[3] == "?" for r in dof):
        it.print("? = number of redundant parameters may be higher")
    if any(r[3] == "*" for r in dof):
        it.print("* = FE nested within cluster; treated as redundant for DoF computation")

    names = [c.name for c in cols] + ["_cons"]
    fullnames = FV.full_names(ds, terms, rows) + ["_cons"]
    bfull = np.zeros(len(cols) + 1)
    Vfull = np.zeros((len(cols) + 1,) * 2)
    idx = keepj + [len(cols)]
    bfull[idx] = bb
    Vfull[np.ix_(idx, idx)] = V
    it.e = {"cmd": "reghdfe", "depvar": depvar, "N": float(N), "r2": r2, "r2_a": r2a, "r2_within": r2w,
            "rmse": rmse, "F": F, "df_r": float(df_r), "df_m": float(k), "df_a": float(df_a),
            "N_clust": float(G), "rss": rss, "clustvar": clvar, "absvars": " ".join(absvars),
            "_b": bfull, "V": Vfull, "_colnames": names, "_fullnames": fullnames, "_sample": sample, "_sample_epoch": ds.row_epoch, "_sample_ds": ds}
    if two_way:
        it.e.update(clustvar=" ".join(clvars), N_clust1=float(counts[0]), N_clust2=float(counts[1]))
    if weighted:
        it.e.update(wtype="aweight", wexp="= " + p.weight[1].strip())
    it.r = {}


@command("estimates", 3)
def cmd_estimates(it, rest):
    w = rest.split(None, 1)
    sub = w[0] if w else ""
    arg = w[1].strip() if len(w) > 1 else ""
    if len(sub) >= 3 and "store".startswith(sub):
        names = arg.split(",")[0].split()
        if len(names) != 1:
            raise StataError("estimates store requires one name", 198)
        if not it.e:
            raise StataError("last estimation results not found, nothing to store", 301)
        it.estimates[names[0]] = dict(it.e)
        return
    if len(sub) >= 3 and "clear".startswith(sub) and not arg:
        # Witnessed (AZEOHU, YL87YD, K60W5D, LJXGBB, 5T2U2K: 29 echoes): silent, and every later read of
        # results follows a new fit or r-class command. No open log reads e() or r() between the clear and
        # the next command that sets them, so we do not guess whether they survive: both refuse until replaced.
        it.estimates.clear()
        it.e = ClearedResults("e()")
        it.r = ClearedResults("r()")
        return
    if len(sub) >= 2 and "table".startswith(sub):
        p = parse_standard(arg, using=False)
        names = p.varlist.split() or ["."]
        keep = str(p.options.get("keep", "")).split()
        drop = str(p.options.get("drop", "")).split()
        for name in names:
            fit = it.e if name == "." else it.estimates.get(name, {})
            if fit.get("_collinear"):
                rows = fit.get("_fullnames", fit["_colnames"])
                require_identified_coefficients(fit, (row for row in rows
                    if (not keep or any(fnmatchcase(row, pat) for pat in keep))
                    and not any(fnmatchcase(row, pat) for pat in drop)))
    raise Unsupported(f"estimates {sub}")


class ClearedResults:
    """e() or r() after `estimates clear` (or a command whose stored results no log shows): any read refuses; the next command that sets results replaces it."""

    def __init__(self, kind, after="estimates clear"):
        object.__setattr__(self, "_kind", kind)
        object.__setattr__(self, "_after", after)

    def _refuse(self, *_a, **_k):
        raise Unsupported(f"reading {self._kind} after {self._after} (no log shows whether it survives)")

    def __getattr__(self, name):
        self._refuse()

    __getitem__ = __setitem__ = __delitem__ = __contains__ = __len__ = __iter__ = __bool__ = _refuse
