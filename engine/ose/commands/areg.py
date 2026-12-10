"""areg: least squares with one absorbed (indicator) variable, with robust or one-way clustered standard errors.

Every number printed here is recorded in docs/estimators/areg.md with its formula, source and the independent
check. The layout and digits come from the authors' log of open-list package NNRVNC (doi:10.7910/DVN/NNRVNC: 17
printed blocks, every one on the package's own .dta files). The same census holds two other release layouts of the
header block (an `Absorbed variable:` line in the header, and in the newest also a compact `F(k, d)`); open-list
packages GQOYSS and YL87YD show them, and only the layout of NNRVNC is printed (docs/estimators/areg.md, "Layouts").

Built: `areg y x..., absorb(v) robust`, `vce(robust)`, `cluster(c)`, `vce(cluster c)` (and the short forms), `if`, `in`,
factor variables through the shared factor-variable path, collinear columns omitted by the within rule `xtreg, fe`
uses. Raised as Unsupported, each by name: no variance option, weights, a `by` prefix, several absorbed variables,
every absorbed category inside a cluster that holds several, more regressors than clusters minus one, a robust fit with
a singular covariance (a clustered one prints `F(rank, df) = .`, as 4YXPHO does), an omitted
column collinear only together with other regressors after absorbing (which one is omitted is not derived), every other
option, and any layout element no open log shows.
"""
import contextlib

import numpy as np
from scipy import stats as SS

from .. import fvars as FV
from .. import missing as M
from ..errors import StataError, Unsupported
from ..interp import command
from ..syntax import opt_lookup, parse_standard
from ..table import NUMW, abbrev, memory_names, name_width, print_table
from .data import row_mask
from .regress import _vce, cluster_codes, covariance_rank
from .xtreg import COLLINEAR_TOL, _group_means, omit_collinear

TITLE = "Linear regression, absorbing indicators"
RIGHT = 50                 # the right-hand block of the header starts in this column (NNRVNC)
CELLW = 11                 # the value after `=` is right-aligned in this many columns
OPTIONS = "Absorb() Robust VCE() CLuster()"
MIN_CATEGORIES, MAX_CATEGORIES = 10, 9999  # the footer row is witnessed for 22 and 23 (NNRVNC), 166 to 1,282 (4YXPHO)


def _refuse_options(options):
    """Each option the fit does not build is refused by its own name."""
    for name, value in options.items():
        try:
            opt_lookup({name: value}, OPTIONS)
        except StataError as exc:
            raise Unsupported(f"areg option {name} (no open log shows it)") from exc


def _absorbed_variable(ds, value):
    if value is True or not str(value).strip():
        raise Unsupported("areg without absorb() (the message is not pinned)")
    words = str(value).split()
    if len(words) != 1:
        raise Unsupported("areg with several absorbed variables (no open log shows them)")
    return ds.find(words[0])


def _plain_factor(term):
    comp = term.comps[0]
    return not term.interaction and comp.factor and comp.base is None and comp.time is None and not term.lone_slope


def _design(ds, terms, rows, level_rows):
    """Design columns in varlist order. A plain `i.v` takes its levels from the rows the `if` and `in` keep, before
    rows with a missing value elsewhere are dropped: a level left with no row in the fit is shown `(empty)`, and
    the lowest of those levels is the base (NNRVNC: levels that only rows with a missing outcome carry; a level that
    one `if` removes does not appear). Other terms use the shared path on the fit rows."""
    others = [t for t in terms if not _plain_factor(t)]
    for var in {c.var for t in others for c in t.comps if c.factor}:
        seen = np.unique(ds.var(var).data[level_rows(var)])
        used = np.unique(ds.var(var).data[rows])
        if seen.size != used.size:
            raise Unsupported(f"areg with a level of {var} that has no row in the fit, inside a term other than "
                              "a plain i.v (the table layout is not pinned)")
    by_term = {}
    if others:
        for col in FV.design(ds, others, rows):
            by_term.setdefault(id(col.term), []).append(col)
    cols = []
    for term in terms:
        if not _plain_factor(term):
            cols.extend(by_term.get(id(term), []))
            continue
        var = term.comps[0].var
        data = ds.var(var).data
        sample = data[level_rows(var)]
        if np.any(sample < 0) or np.any(sample != np.floor(sample)):
            raise Unsupported(f"factor variable {var} with negative or non-integer values")
        levels = np.unique(sample)
        for level in (levels if levels.size == 1 else levels[1:]):
            column = (data[rows] == level).astype(np.float64)
            cols.append(FV.Column(f"{int(level)}.{var}", column, term, [level]))
    return cols


@contextlib.contextmanager
def _level_numbers(ds, cols):
    """The table names a factor level by its number, whatever value label the variable carries (NNRVNC: two
    value-labelled factors print as `2.name`). The labels are set aside while the table is drawn."""
    saved = {}
    for col in cols:
        for comp in col.term.comps:
            if comp.factor and comp.var not in saved:
                saved[comp.var] = ds.var(comp.var).vlabel
    try:
        for name in saved:
            ds.var(name).vlabel = ""
        yield
    finally:
        for name, label in saved.items():
            ds.var(name).vlabel = label


def _refuse_joint_omission(xc, xw, scale, keep):
    """Refuse a fit whose omitted column is collinear only together with other regressors after absorbing.

    Two omissions are determined: a column constant within the absorbed categories (its own within part is zero),
    and a column collinear with earlier columns before absorbing (the varlist-order rule `regress` uses). A column
    that is neither is one of several that are collinear only jointly with the absorbed categories (for example
    2.v, 3.v and 4.v when every category holds either v == 1 only or a mix of 2, 3 and 4). Which of them is
    omitted decides the others' coefficients: they shift by a constant and can change sign. The engine would omit
    the last one; 4YXPHO's log omits a lower-numbered one, by a rule not derived (docs/estimators/areg.md). Until
    that rule is derived such a fit is refused rather than printed under another parameterization.
    xc: regressors centred on the overall mean; xw: within-demeaned; scale: the norm of each column of xc."""
    if keep.all():
        return
    raw_keep, _ = omit_collinear(xc, scale)
    own = np.linalg.norm(xw, axis=0)
    for j in np.flatnonzero(~keep):
        absorbed = scale[j] == 0 or own[j] / scale[j] <= COLLINEAR_TOL
        if not absorbed and raw_keep[j]:
            raise Unsupported("areg omitting one of several regressors that are collinear only together with the "
                              "absorbed categories (which one is omitted is not derived; it changes the others' "
                              "coefficients)")


def fit_absorbed(x, y, codes, cl_codes=None):
    """Within fit with the absorbed categories counted in the degrees of freedom. See docs/estimators/areg.md.

    x: N x K regressors without the constant, in varlist order; y: N; codes: absorbed category per row;
    cl_codes: cluster per row, or None for the heteroskedasticity-robust covariance.
    Returns b (kept slopes, then the constant), V, `keep`, df_a, df_r, F and the fit statistics."""
    n_obs = len(y)
    counts = np.bincount(codes).astype(float)
    n_cat = len(counts)
    xbar, ybar = _group_means(x, codes, counts), _group_means(y, codes, counts)
    xw, yw = x - xbar[codes], y - ybar[codes]
    scale = np.linalg.norm(x - x.mean(axis=0), axis=0)
    keep, _ = omit_collinear(xw, scale)
    _refuse_joint_omission(x - x.mean(axis=0), xw, scale, keep)
    k = int(keep.sum())
    if k == 0:
        raise Unsupported("areg with every regressor omitted (layout not pinned)")
    df_a = n_obs - k - n_cat
    if df_a <= 0:
        raise Unsupported("areg with no residual degrees of freedom (the message is not pinned)")
    xk, xwk = x[:, keep], xw[:, keep]
    b = np.linalg.lstsq(xwk, yw, rcond=None)[0]
    resid = yw - xwk @ b
    rss = float(resid @ resid)
    xm = xk.mean(axis=0)
    cons = float(y.mean() - xm @ b)
    tss = float(np.sum((y - y.mean()) ** 2))

    # Influence of each row on (slopes, constant). The constant is the grand mean of y minus the grand mean of x
    # times the slopes, so its error is the mean residual less the slopes' error carried through the means.
    bread = np.linalg.inv(xwk.T @ xwk)
    slope_influence = (xwk @ bread) * resid[:, None]
    cons_influence = resid * (1.0 / n_obs - xwk @ (bread @ xm))
    influence = np.column_stack([slope_influence, cons_influence])
    if cl_codes is None:
        meat = influence.T @ influence
        scale = n_obs / df_a
        df_t = df_a
    else:
        n_cl = int(cl_codes.max()) + 1
        scores = np.zeros((n_cl, k + 1))
        np.add.at(scores, cl_codes, influence)
        meat = scores.T @ scores
        scale = n_cl / (n_cl - 1) * (n_obs - 1) / df_a
        df_t = n_cl - 1
    v = scale * meat
    v_slopes = v[:k, :k]
    f_stat = float(b @ np.linalg.solve(v_slopes, b)) / k
    r2 = 1.0 - rss / tss
    return {"b": np.r_[b, cons], "V": v, "keep": keep, "k": k, "n_cat": n_cat, "df_a": df_a, "df_t": df_t,
            "F": f_stat, "rss": rss, "tss": tss, "r2": r2, "r2_a": 1.0 - (1.0 - r2) * (n_obs - 1) / df_a,
            "rmse": float(np.sqrt(rss / df_a)), "slopes_V": v_slopes}


def footer_row(name, width, n_cat):
    """The row under the coefficient table: the absorbed variable's (abbreviated) name in the stub, the word
    `absorbed`, and `(G categories)` right-aligned to the table's right edge, whatever the number of digits of G
    (22 and 23 in NNRVNC; 3 and 4 digits in 4YXPHO, where only the opening bracket moves)."""
    head = f"{name:>{width}} |   absorbed"
    return head + f"({n_cat} categories)".rjust(width + NUMW - len(head))


def _all_nested(codes, cl_codes):
    """Whether every absorbed category lies inside a single cluster (absorbing the cluster variable itself does)."""
    n_cl = int(cl_codes.max()) + 1
    pairs = np.unique(codes.astype(np.int64) * n_cl + cl_codes)
    return bool(np.all(np.bincount(pairs // n_cl) == 1))


def _cell(text):
    if len(text) > CELLW:
        raise Unsupported("areg header value wider than the column the log shows")
    return text


def _right(label, value):
    return " " * RIGHT + f"{label:<16}={_cell(value):>{CELLW}}"


def _header(it, n_obs, fit, p_value):
    """With a singular slope covariance (rank r below K) the log prints `F(r, df)` and a dot for `F` and `Prob > F`
    (4YXPHO, 6 blocks: r = K - 1 in five, K - 2 in one; docs/estimators/areg.md, "Singular covariance")."""
    it.print("")
    df_m = fit["rank"]
    if df_m > 9999 or fit["df_t"] > 9999999:
        raise Unsupported("areg F degrees of freedom wider than the field the log shows")
    singular = df_m < fit["k"]
    it.print(f"{TITLE:<{RIGHT}}{'Number of obs':<16}={_cell(str(n_obs)):>{CELLW}}")
    it.print(_right(f"F({df_m:4d},{fit['df_t']:7d})", "." if singular else f"{fit['F']:.2f}"))
    it.print(_right("Prob > F", "." if singular else f"{p_value:.4f}"))
    it.print(_right("R-squared", f"{fit['r2']:.4f}"))
    it.print(_right("Adj R-squared", f"{fit['r2_a']:.4f}"))
    it.print(_right("Root MSE", f"{fit['rmse']:.4f}"))
    it.print("")


@command("areg")
def cmd_areg(it, rest):
    try:
        parsed = parse_standard(rest, using=False)
        _refuse_options(parsed.options)
        opts = opt_lookup(parsed.options, OPTIONS)
    except StataError as exc:
        raise Unsupported(f"areg syntax ({exc.msg})") from exc
    if parsed.weight or parsed.exp is not None:
        raise Unsupported("areg with weights (no open log shows an unweighted fit's weighted counterpart)")
    ds = it.ds
    absorbed = _absorbed_variable(ds, opts.get("absorb", True))
    try:
        kind, clvar = _vce(opts)
    except Unsupported as exc:
        if "two different cluster variables" in str(exc):
            raise Unsupported("areg with two different cluster variables") from exc
        raise Unsupported(f"areg vce({opts.get('vce')}) (only robust and one-way cluster are pinned by a log)") from exc
    if kind is None:
        raise Unsupported("areg without a variance option (no open log prints one)")
    words = parsed.varlist.split()
    if len(words) < 2:
        raise Unsupported("areg requires an outcome and regressors")
    outcome = ds.find(words[0])
    if outcome.isstr:
        raise StataError("type mismatch", 109)
    cluster = ds.find(clvar) if clvar is not None else None
    terms = FV.parse(ds, " ".join(words[1:]))
    if not terms:
        raise Unsupported("areg with no regressors")
    if any(c.time is not None for t in terms for c in t.comps):
        raise Unsupported("areg with time-series operators")

    selected = row_mask(it, parsed)
    needed = [outcome.name, absorbed.name] + FV.variables(terms) + ([cluster.name] if cluster is not None else [])
    mask = FV.complete_cases(ds, needed, selected)
    rows = np.flatnonzero(mask)
    if not len(rows):
        raise StataError("no observations", 2000)
    cols = _design(ds, terms, rows, lambda var: np.flatnonzero(FV.complete_cases(ds, [var], selected)))
    x = np.column_stack([c.data for c in cols]).astype(np.float64)
    y = outcome.data[rows].astype(np.float64)
    codes = cluster_codes(absorbed, rows)
    cl_codes = cluster_codes(cluster, rows) if cluster is not None else None
    if cl_codes is not None:
        if int(cl_codes.max()) < 1:
            raise Unsupported("areg with a single cluster (the message is not pinned)")
    if cl_codes is not None and _all_nested(codes, cl_codes) and int(codes.max()) != int(cl_codes.max()):
        raise Unsupported("areg with every absorbed category nested in a cluster that holds several categories (the "
                          "witnessed form, 4YXPHO, absorbs the cluster variable itself: one category per cluster)")
    try:
        fit = fit_absorbed(x, y, codes, cl_codes)
    except np.linalg.LinAlgError as exc:
        raise Unsupported("areg singular moment matrix") from exc
    k = fit["k"]
    if cl_codes is not None and k > fit["df_t"]:
        raise Unsupported("areg, cluster with more regressors than clusters minus one (F is shown as missing; the "
                          "degrees of freedom of that layout are not pinned)")
    rank = covariance_rank(fit["slopes_V"], "areg covariance")
    if rank < k:
        # 4YXPHO prints this only for clustered fits; no open log prints a robust fit with a singular covariance.
        if cl_codes is None or rank < 1:
            raise Unsupported("areg with a singular robust covariance, or a covariance of rank zero (no open log "
                              "prints one)")
        # The log's Root MSE divides by N - rank - G in all six such blocks (the rank K - 2 block too); Adj
        # R-squared, the standard errors and t keep N - K - G (docs/estimators/areg.md, "Singular covariance").
        fit["F"] = M.SYSMISS
        fit["rmse"] = float(np.sqrt(fit["rss"] / (fit["df_a"] + k - rank)))
    fit["rank"] = rank
    b, v, keep = fit["b"], fit["V"], fit["keep"]
    se = np.sqrt(np.diag(v))
    if not (np.all(np.isfinite(b)) and np.all(np.isfinite(se) & (se > 0))):
        raise Unsupported("areg coefficient or standard error outside the numeric range")
    df_t = fit["df_t"]
    p_value = float(SS.f.sf(fit["F"], k, df_t)) if rank == k else M.SYSMISS
    n_obs = len(rows)
    tcrit = SS.t.ppf(0.975, df_t)
    stats = [(bj, sj, bj / sj, 2 * SS.t.sf(abs(bj / sj), df_t), bj - tcrit * sj, bj + tcrit * sj)
             for bj, sj in zip(b, se)]
    if not np.isfinite(stats).all():
        raise Unsupported("areg coefficient table outside the numeric range")
    rows_stats, pos = [], 0
    for flag in keep:
        rows_stats.append(stats[pos] if flag else None)
        pos += int(flag)
    for col, flag in zip(cols, keep):
        col.omitted = not flag
        if not flag and not col.data.any():
            col.status = "empty"

    if not it.quiet:
        if not MIN_CATEGORIES <= fit["n_cat"] <= MAX_CATEGORIES:
            raise Unsupported(f"areg with fewer than {MIN_CATEGORIES} or more than {MAX_CATEGORIES} absorbed "
                              "categories (the footer line is witnessed for 2-, 3- and 4-digit counts)")
        for col in cols:
            if col.omitted:
                it.print_wrapped(f"note: {col.name} omitted because of collinearity")
        with _level_numbers(ds, cols):
            width = name_width(it, cols, depvar=outcome.name, legacy=True, exact_fit_abbreviates=True)
            _header(it, n_obs, fit, p_value)
            if cl_codes is not None:
                it.print(f"(Std. Err. adjusted for {int(cl_codes.max()) + 1} clusters in {cluster.name})"
                         .rjust(width + NUMW))
            tail = [footer_row(abbrev(absorbed.name, width, names=memory_names(it)), width, fit["n_cat"])]
            print_table(it, outcome.name, cols, rows_stats, stats[-1], "Robust", legacy=True, namew=width,
                        tail=tail, closing_rule=False)

    full = len(cols) + 1
    idx = [j for j, flag in enumerate(keep) if flag] + [len(cols)]
    bfull = np.zeros(full)
    vfull = np.zeros((full, full))
    bfull[idx] = b
    vfull[np.ix_(idx, idx)] = v
    names = [c.name for c in cols] + ["_cons"]
    it.e = {"cmd": "areg", "depvar": outcome.name, "absvar": absorbed.name, "N": float(n_obs), "r2": fit["r2"],
            "r2_a": fit["r2_a"], "rmse": fit["rmse"], "F": fit["F"], "df_m": float(rank), "df_r": float(df_t),
            "df_a": float(fit["df_a"]), "rss": fit["rss"], "mss": fit["tss"] - fit["rss"],
            "vce": kind, "vcetype": "Robust", "_b": bfull, "V": vfull, "_colnames": names, "_cols": cols,
            "_sample": mask, "_sample_epoch": ds.row_epoch, "_sample_ds": ds, "k_absorb": float(fit["n_cat"]),
            "_unpinned": {key: "no open log reads it after areg" for key in ("df_a", "k_absorb", "mss")}}
    if cl_codes is not None:
        it.e.update({"N_clust": float(int(cl_codes.max()) + 1), "clustvar": cluster.name})
    it.r = {}
