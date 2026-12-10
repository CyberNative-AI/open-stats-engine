"""logit: binary logistic regression by maximum likelihood; default (observed information) or one-way clustered covariance.

Every number printed here is recorded in docs/estimators/logit.md with its formula, source and the
independent check. The layout and the iteration log come from the authors' logs of open-list package
5T2U2K (Replication.log: 8 `logit` blocks, all replayed; Replication_Appendix.log: 28 more, 20 replayed).
Clustered covariance (`cl(v)`, `vce(cluster v)`, `nolog`): the layout and the digits come from open-list package
AIZHJO (156 `logit` commands in the authors' log, all with cluster()); see docs/estimators/logit.md.
Bare `robust` / `vce(robust)` (no cluster): the same sandwich with every row its own cluster; package EX9SDT (34
`logit` commands in the authors' two logs); see docs/estimators/logit.md.
Perfect predictors and a sole level of `i.v`: plain variables and `c.a#c.b` products print the older release's notes
(AIZHJO), two-level factors the newer release's (EX9SDT); see docs/estimators/logit.md.
Configurations not built raise Unsupported: weights, offset(),
constraints(), or, noconstant, level(), vce() other than robust and cluster, unwitnessed collinearity or
perfect predictions, fitted probabilities within 1e-5 of 0 or 1, outcomes other than 0 and 1, a log likelihood of 1e5 or
more in absolute value.
"""
import numpy as np
from scipy import stats as SS

from .. import fvars as FV
from .. import ml as ML
from ..errors import StataError, Unsupported
from ..fmt import gnum
from ..interp import command
from ..syntax import opt_lookup, parse_standard
from ..table import NUMW, abbrev, name_width, print_table
from .data import row_mask
from .regress import _vce, cluster_codes

LEFT = 56          # header: the left block is 56 columns, then the right label, " = ", a 6-wide value
MAXITER = 16000    # Stata's default; the loop stops as "not converged" long before in every case seen
DETERMINED = 1e-5   # fitted probability this close to 0 or 1: every AIZHJO block with the note has >= 33 such
                     # observations, every block without it none (replay of 156 blocks); refused, see docs


def _ll(y, eta):
    """Log likelihood of a logit with linear predictor eta, stable for large |eta|."""
    return float(np.sum(y * eta - np.logaddexp(0.0, eta)))


def sandwich(X, y, b, codes):
    """One-way clustered covariance of the logit MLE: G/(G-1) A^-1 (sum_g s_g s_g') A^-1.

    A = X'WX with W = diag(p(1-p)); s_g = sum over the observations of cluster g of x_i (y_i - p_i);
    codes: integer cluster code per row. The factor G/(G-1) is the one of three candidates (G/(G-1), N/(N-1),
    none) that reproduces the authors' digits (docs/estimators/logit.md). Returns (V, G)."""
    p = 1.0 / (1.0 + np.exp(-(X @ b)))
    A = (X * (p * (1.0 - p))[:, None]).T @ X
    G = int(codes.max()) + 1
    U = np.zeros((G, X.shape[1]))
    np.add.at(U, codes, X * (y - p)[:, None])
    Ai = np.linalg.inv(A)
    return G / (G - 1.0) * (Ai @ (U.T @ U) @ Ai), G


def newton(X, y, expand=True):
    """Newton-Raphson for the logit likelihood from the constant-only fit (constant is the last column).

    Starting values: slopes 0, constant log(ybar/(1-ybar)); iteration 0 is that log likelihood.
    Direction: d = (X'WX)^-1 X'(y - p) with W = diag(p(1-p)).
    Step and stopping rule: the shared ones in ose/ml.py (full step, halved on a fall, else expanded by 1/8,
    1/4, 1/2, ... while the log likelihood rises; stop when the log likelihood moved by less than 1e-7 relative and
    g'H^-1 g < 1e-5). expand=False is step rule 1 (plain full step, halved on a fall), kept for the record in
    docs/estimators/logit.md: it misses 4 of the 8 authors' iteration logs in 5T2U2K.

    Returns (b, V, lls, converged) with lls[k] the log likelihood at iteration k."""
    N, k = X.shape
    ybar = float(y.mean())
    b = np.zeros(k)
    b[-1] = np.log(ybar / (1.0 - ybar))
    ll = _ll(y, X @ b)
    lls = [ll]
    for _ in range(MAXITER):
        p = 1.0 / (1.0 + np.exp(-(X @ b)))
        w = p * (1.0 - p)
        d = np.linalg.solve((X * w[:, None]).T @ X, X.T @ (y - p))
        s, (nll, _) = ML.step(lambda t: (_ll(y, X @ (b + t * d)), None), ll, expand=expand)
        b, prev, ll = b + s * d, ll, nll
        lls.append(ll)
        p = 1.0 / (1.0 + np.exp(-(X @ b)))
        A = (X * (p * (1.0 - p))[:, None]).T @ X
        if ML.converged(prev, ll, ML.nr_measure(X.T @ (y - p), A)):
            return b, np.linalg.inv(A), lls, True
    return b, None, lls, False


def _lltext(x):
    if not (1e-4 <= abs(x) < 1e5):
        raise Unsupported("logit: log likelihood outside the range seen in a log (format not pinned)")
    return gnum(x, 10)


def iteration_line(i, word, ll):
    """`Iteration 3:   log likelihood = -123.45678  `; the label is 14 wide, so `Iteration 10:  log` has 2 spaces."""
    return f"{f'Iteration {i}:':<14} log {word} = {_lltext(ll):>10}  "


def _hdr(left, label, value):
    return f"{left:<{LEFT}}{label:<13} = {value:>6}"


def _predicts_perfectly(y):
    return y.size > 0 and y.min() == y.max()


def _lev(x):
    return str(int(x))


def _one_level_terms(ds, terms, rows):
    """{term: level} for plain `i.v` terms whose estimation sample holds one level of v.

    The check is `fvars.refuse_one_level`; here its refusal is caught because the newer-release layout
    (EX9SDT) is built: the level is omitted with a collinearity note and the table row reads `(omitted)`. A variable
    that appears in another term stays refused by `FV.design`."""
    uses = {}
    for t in terms:
        for c in t.comps:
            uses[c.var] = uses.get(c.var, 0) + 1
    out = {}
    for t in terms:
        if t.interaction or t.lone_slope or t.continuous_product:
            continue
        c = t.comps[0]
        if not c.factor or c.base is not None or c.time is not None or uses[c.var] != 1:
            continue
        x = ds.var(c.var).data[rows]
        if np.any(x < 0) or np.any(x != np.floor(x)):
            continue            # FV.design refuses it with its own message
        lv = np.unique(x)
        try:
            FV.refuse_one_level(c.var, lv)
        except Unsupported:
            out[t] = lv[0]
    return out


def _design(ds, terms, rows):
    """FV.design, with the one-level factors of `_one_level_terms` as omitted all-ones columns in varlist order."""
    single = _one_level_terms(ds, terms, rows)
    cols = FV.design(ds, [t for t in terms if t not in single], rows)
    if not single:
        return cols, []
    by_term = {}
    for c in cols:
        by_term.setdefault(c.term, []).append(c)
    out, omitted = [], []
    for t in terms:
        if t in single:
            col = FV.Column(f"{_lev(single[t])}.{t.comps[0].var}", np.ones(len(rows)), t, [single[t]])
            col.omitted = True
            out.append(col)
            omitted.append(col)
        else:
            out.extend(by_term.get(t, []))
    return out, omitted


def _plain_factor(col):
    t = col.term
    return not (t.interaction or t.lone_slope or t.continuous_product) and t.comps[0].factor \
        and t.comps[0].base is None


def _prediction_notes(ds, cols, rows, y):
    """Apply supported perfect-prediction cuts in design order.

    Returns (keep, notes, style). style is "old" for the plain-variable layout (AIZHJO: `dropped`, no punctuation)
    and "new" for the factor-level layout (EX9SDT: `omitted`, punctuated); the two are not mixed."""
    keep = np.ones(len(rows), dtype=bool)
    notes = []
    styles = set()
    for col in cols:
        if col.omitted:
            continue
        nonzero = keep & (col.data != 0)
        outcome = y[nonzero]
        if not _predicts_perfectly(outcome):
            continue
        factor_level = False
        if _plain_factor(col):
            # EX9SDT: a two-level `i.v` whose non-base level predicts the outcome. Stata names the base indicator:
            # `0.v != 1` is the set of rows where v is the other level.
            comp = col.term.comps[0]
            lv = np.unique(ds.var(comp.var).data[rows])
            if lv.size != 2 or col.levels[0] != lv[1]:
                raise Unsupported("logit with a perfect predictor outside the supported binary and product forms")
            factor_level = True
            label = f"{_lev(lv[0])}.{comp.var}"
        elif col.term.continuous_product:
            # The open log has products of a binary indicator and a numeric variable.
            binary = any(np.isin(c.data(ds, rows), (0, 1)).all() for c in col.term.comps)
        else:
            comp = col.term.comps[0]
            binary = not (comp.factor or comp.time or col.term.interaction) and np.isin(col.data, (0, 1)).all()
        if not factor_level and not binary:
            raise Unsupported("logit with a perfect predictor outside the supported binary and product forms")
        keep[nonzero] = False
        if not keep.any() or _predicts_perfectly(y[keep]):
            raise Unsupported("logit when perfect prediction leaves no variation in the outcome")
        result = "success" if outcome[0] == 1 else "failure"
        if factor_level:
            # The column stays; with no rows left it is reported as (empty) with a collinearity note.
            styles.add("new")
            notes.append((f"note: {label} != 1 predicts {result} perfectly;",
                          f"      {label} omitted and {len(outcome):,} obs not used."))
        else:
            col.omitted = True
            styles.add("old")
            notes.append((f"note: {col.name} != 0 predicts {result} perfectly",
                          f"      {col.name} dropped and {len(outcome):,} obs not used"))
    if len(styles) > 1:
        raise Unsupported("logit with perfect predictors of both the plain-variable and factor-level layouts "
                          "(mix not seen in a log)")
    return keep, notes, (styles.pop() if styles else None)


def _restrict_design(cols, keep, single):
    """Keep table rows for the retained sample; return [(name, style)] for the collinearity notes, in design order.

    A product zeroed by earlier cuts is omitted ("old" layout, AIZHJO). A plain factor column zeroed by the cuts is
    shown as (empty), and a one-level factor from `_design` as (omitted) ("new" layout, EX9SDT)."""
    collinear = []
    for col in cols:
        cut = col.data[keep]
        if col in single:
            collinear.append((col.name, "new"))
        elif not col.omitted and np.any(col.data) and not np.any(cut):
            if col.term.continuous_product:
                col.omitted = True
                collinear.append((col.name, "old"))
            elif _plain_factor(col):
                col.omitted = True
                col.status = "empty"
                collinear.append((col.name, "new"))
        col.data = cut
    return collinear


def _matching_table_columns(cols, width):
    """When plain covariates abbreviate identically, retain more of their suffixes."""
    names = [col.name for col in cols]
    by_label = {}
    for j, name in enumerate(names):
        by_label.setdefault(abbrev(name, width), []).append(j)
    labels = [abbrev(name, width) for name in names]
    assigned = set(by_label)
    for indices in by_label.values():
        if len(indices) == 1:
            continue
        for suffix in range(2, width - 1):
            candidates = [names[j][:width - suffix - 1] + "~" + names[j][-suffix:] for j in indices]
            if len(set(candidates)) == len(indices) and not assigned.intersection(candidates):
                for j, candidate in zip(indices, candidates):
                    labels[j] = candidate
                assigned.update(candidates)
                break
        else:
            raise Unsupported("psmatch2 covariate names cannot be distinguished in the coefficient table")
    return [FV.Column(label, col.data, FV.Term([FV.Comp(label, False)]), [])
            for label, col in zip(labels, cols)]


@command("logit", 5)
def cmd_logit(it, rest, *, matching=False):
    p = parse_standard(rest, using=False)
    if p.weight:
        raise Unsupported("logit with weights")
    try:
        o = opt_lookup(p.options, "Robust VCE() CLuster() NOLog")
    except StataError as e:
        raise Unsupported(f"logit option ({e.msg})")
    nolog = "nolog" in o
    vce, clvar = _vce(o)
    ds = it.ds
    toks = p.varlist.split()
    if not toks:
        raise StataError("varlist required", 100)
    depvar = ds.find(toks[0]).name
    if ds.var(depvar).isstr:
        raise StataError("type mismatch", 109)
    terms = FV.parse(ds, " ".join(toks[1:]), allow_continuous_product=True)
    if not terms:
        raise Unsupported("logit with no regressors")
    if clvar is not None:
        clvar = ds.find(clvar).name
    mask = FV.complete_cases(ds, [depvar] + FV.variables(terms) + ([clvar] if clvar else []), row_mask(it, p))
    rows = np.nonzero(mask)[0]
    N = len(rows)
    if N == 0:
        raise StataError("no observations", 2000)
    y = ds.var(depvar).data[rows].astype(np.float64)
    if not np.all((y == 0) | (y == 1)):
        raise Unsupported("logit with an outcome other than 0 and 1 (message not pinned)")
    if y.min() == y.max():
        raise StataError("outcome does not vary", 2000)
    cols, single = _design(ds, terms, rows)
    matching_omissions = []
    if matching:
        kept = set(ML.independent_columns(np.column_stack([col.data for col in cols])))
        for j, col in enumerate(cols):
            if j in kept:
                continue
            col.omitted = True
            matching_omissions.append(col.name)
    keep, notes, style = _prediction_notes(ds, cols, rows, y)
    if matching and (notes or not any(not col.omitted for col in cols)):
        raise Unsupported("psmatch2 with perfect prediction or no estimable covariates")
    collinear = _restrict_design(cols, keep, single)
    styles = {s for _, s in collinear} | ({style} if style else set())
    if len(styles) > 1:
        raise Unsupported("logit with collinearity notes of both the plain-variable and factor-level layouts "
                          "(mix not seen in a log)")
    style = styles.pop() if styles else None
    if style == "new" and nolog:
        raise Unsupported("logit with factor-level omission notes and nolog (layout not seen in a log)")
    rebuild = None
    if notes or single:
        # Follow-up commands check the fit-time design against the data in memory. On the retained rows alone a cut
        # factor holds one level, and a factor can hold one level in the sample itself (an omitted column); FV.design
        # refuses both, so they rebuild the design the way the fit did: on the rows before any cut, then restricted
        # to the rows kept.
        def rebuild(ds=ds, terms=terms, before=rows, keep=keep.copy()):
            fresh, _ = _design(ds, terms, before)
            for col in fresh:
                col.data = col.data[keep]
            return fresh
    if notes:
        # Clusters are counted on the retained rows: the AIZHJO log prints the reduced count after cuts that empty
        # some clusters (docs/estimators/logit.md, "Perfect prediction").
        mask[rows[~keep]] = False
        rows = rows[keep]
        y = y[keep]
        N = len(rows)
        if any(_predicts_perfectly(y[col.data != 0]) for col in cols if not col.omitted):
            raise Unsupported("logit with a new perfect predictor earlier in the varlist after dropping rows")
    fitted = [j for j, col in enumerate(cols) if not col.omitted] + [len(cols)]
    X = np.column_stack([cols[j].data for j in fitted[:-1]] + [np.ones(N)])
    if matching:
        center = X[:, :-1].mean(axis=0)
        scale = X[:, :-1].std(axis=0)
        X[:, :-1] = (X[:, :-1] - center) / scale
    k = X.shape[1]
    if (notes or single) and k == 1:
        raise Unsupported("logit when perfect prediction leaves no estimable regressors")
    if np.linalg.matrix_rank(X) < k:
        raise Unsupported("logit with collinear regressors (omission note not seen in an open-list log)")
    try:
        b, V, lls, conv = newton(X, y)
    except np.linalg.LinAlgError as exc:
        raise Unsupported("logit with singular information during the fit") from exc
    if not conv:
        raise Unsupported("logit did not converge (message not pinned)")
    if float(np.max(np.abs(b))) > 20:
        raise Unsupported("logit with an extreme coefficient (possible separation; layout not pinned)")
    pf = 1.0 / (1.0 + np.exp(-(X @ b)))
    if float(pf.min()) < DETERMINED or float(pf.max()) > 1.0 - DETERMINED:
        raise Unsupported("logit with observations whose fitted probability is within 1e-5 of 0 or 1 (the log prints "
                          "a `completely determined` note whose count is not reproduced, and the last digits "
                          "depend on the iteration path)")
    ll, ll0 = lls[-1], lls[0]
    if matching:
        transform = np.diag(np.r_[1 / scale, 1.0])
        transform[-1, :-1] = -center / scale
        b = transform @ b
        V = transform @ V @ transform.T
    df_m = k - 1
    r2p = 1.0 - ll / ll0
    if vce is None:
        chi2 = 2.0 * (ll - ll0)
        G = None
    else:
        codes = np.arange(N) if clvar is None else cluster_codes(ds.var(clvar), rows)   # robust: each row a cluster
        G = int(codes.max()) + 1
        if G < 2:
            raise StataError("insufficient observations", 2001)
        if G < k:
            raise Unsupported("logit, cluster with fewer clusters than parameters (the Wald test is not "
                              "available; layout not pinned)")
        V, G = sandwich(X, y, b, codes)
        bs = b[:-1]
        chi2 = float(bs @ np.linalg.solve(V[:-1, :-1], bs))     # Wald test that every slope is zero
    pchi = float(SS.chi2.sf(chi2, df_m))
    se = np.sqrt(np.diag(V))
    zc = SS.norm.ppf(0.975)

    def row(j):
        z = b[j] / se[j]
        return (b[j], se[j], z, 2 * SS.norm.sf(abs(z)), b[j] - zc * se[j], b[j] + zc * se[j])

    stats = [None] * len(cols)
    for j, col_index in enumerate(fitted[:-1]):
        stats[col_index] = row(j)

    word = "likelihood" if vce is None else "pseudolikelihood"
    if style == "new":
        # Newer-release layout (EX9SDT): a blank line first, then each prediction note pair followed by a blank line,
        # then the collinearity notes, then `Iteration 0` with no blank line before it.
        it.print("")
        for prediction, loss in notes:
            it.print(prediction)
            it.print(loss)
            it.print("")
        for name, _ in collinear:
            it.print(f"note: {name} omitted because of collinearity")
    else:
        # Older-release layout (AIZHJO, nolog): the notes come straight after the command, then the usual output
        # with its leading blank line.
        for prediction, loss in notes:
            it.print(prediction)
            it.print(loss)
            it.print("")
        for name, _ in collinear:
            it.print(f"note: {name} omitted because of collinearity")
        for name in matching_omissions:
            it.print(f"note: {name} omitted because of collinearity.")
        it.print("")
    if not nolog:
        for i, v in enumerate(lls):
            it.print(iteration_line(i, word, v))
        it.print("")
    it.print(_hdr("Logistic regression", "Number of obs", f"{N:,}"))
    it.print(_hdr("", f"{'LR' if vce is None else 'Wald'} chi2({df_m})", f"{chi2:.2f}"))
    it.print(_hdr("", "Prob > chi2", f"{pchi:.4f}"))
    it.print(_hdr(f"Log {word} = {_lltext(ll)}", "Pseudo R2", f"{r2p:.4f}"))
    it.print("")
    if clvar is not None:
        # Right-aligned to the table's width, as regress does.
        tw = name_width(it, cols, depvar=depvar) + NUMW
        it.print(f"(Std. err. adjusted for {G:,} clusters in {clvar})".rjust(tw))
    if matching:
        width = name_width(it, cols, depvar=depvar)
        print_table(it, depvar, _matching_table_columns(cols, width), stats, row(k - 1), None, stat="z", namew=width)
    else:
        print_table(it, depvar, cols, stats, row(k - 1), None if vce is None else "Robust", stat="z")

    b_full = np.zeros(len(cols) + 1)
    V_full = np.zeros((len(b_full), len(b_full)))
    b_full[fitted] = b
    V_full[np.ix_(fitted, fitted)] = V
    names = [c.name for c in cols] + ["_cons"]
    it.e = {"cmd": "logit", "depvar": depvar, "N": float(N), "ll": ll, "ll_0": ll0, "r2_p": r2p,
            "chi2": chi2, "p": pchi, "df_m": float(df_m), "rank": float(k), "converged": 1.0,
            "ic": float(len(lls) - 1), "k": float(k), "k_eq": 1.0, "k_dv": 1.0,
            "_b": b_full, "V": V_full, "_colnames": names, "_cols": cols, "_sample": mask,
            "_sample_epoch": ds.row_epoch, "_sample_ds": ds}
    if rebuild is not None:
        it.e["_rebuild"] = rebuild
    if matching:
        it.e["_match_scores"] = pf
    if vce is not None:
        it.e.update({"vce": vce, "vcetype": "Robust", "chi2type": "Wald"})
        if clvar is not None:
            it.e.update({"N_clust": float(G), "clustvar": clvar})
    it.r = {}
