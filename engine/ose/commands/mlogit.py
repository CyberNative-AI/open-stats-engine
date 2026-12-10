"""mlogit: multinomial logistic regression by maximum likelihood; default (observed information) or robust covariance.

Every number printed here is recorded in docs/estimators/mlogit.md with its formula, source and the independent
check. The layout and the iteration log come from the authors' log of open-list package EX9SDT
(Replication_Appendix_Log.log: 7 `mlogit … , base(1) [robust]` blocks on a four-outcome variable, each followed by
`margins, dydx(i.x) atmeans post`).

Configurations not built raise Unsupported: weights, a base outcome not given as `base(#)` (the spelling in the log;
the default base is the most frequent outcome, unwitnessed), `rrr`, constraints(), noconstant, level(), cluster or
other vce(), an outcome that is not a nonnegative integer or is value-labelled, one outcome level, collinear
regressors (no omission note in the log), multi-row factor or interaction terms (no panel layout in the log),
non-convergence, a coefficient beyond 20 in absolute value, and an outcome completely determined by the regressors.
"""
import numpy as np
from scipy import stats as SS

from .. import fvars as FV
from .. import ml as ML
from ..errors import StataError, Unsupported
from ..interp import command
from ..syntax import opt_lookup, parse_standard
from ..table import print_panels, name_width, panel_rows
from .data import row_mask
from .logit import _hdr, _lltext
from .regress import _vce

MAXITER = 16000
MAX_COEF = 20.0         # beyond this the fit is near separation in a direction the log does not show; refused
DETERMINED = 1e-5       # an outcome whose rows all have fitted Pr > 1 - this, and all other rows < this, is refused.
# A regressor level falling wholly in one outcome is not refused: EX9SDT log 10871675 l.2051 prints such a coefficient
# (above 10) with no note, and the shared stopping rule reproduces it and its robust SE to the last digit.


def probabilities(X, B):
    """Outcome probabilities, base first: P[:, 0] for the base, P[:, 1 + j] for column j of B (N x J)."""
    E = np.column_stack([np.zeros(X.shape[0]), X @ B])
    E -= E.max(axis=1, keepdims=True)
    P = np.exp(E)
    return P / P.sum(axis=1, keepdims=True)


def loglik(X, Y, B):
    """Multinomial log likelihood; Y holds the indicators of the non-base outcomes (N x J)."""
    E = X @ B
    return float(np.sum(Y * E) - np.sum(np.logaddexp.reduce(
        np.column_stack([np.zeros(X.shape[0]), E]), axis=1)))


def score_info(X, Y, B):
    """(g, H): gradient and information (negative Hessian), parameters stacked outcome by outcome."""
    N, k = X.shape
    J = Y.shape[1]
    P = probabilities(X, B)[:, 1:]
    g = (X.T @ (Y - P)).T.ravel()
    H = np.empty((J * k, J * k))
    for a in range(J):
        for c in range(a, J):
            w = P[:, a] * ((1.0 if a == c else 0.0) - P[:, c])
            block = (X * w[:, None]).T @ X
            H[a * k:(a + 1) * k, c * k:(c + 1) * k] = block
            H[c * k:(c + 1) * k, a * k:(a + 1) * k] = block.T
    return g, H


def newton(X, Y, n_base):
    """Newton-Raphson from the constant-only fit (constant is the last column of X).

    Starting values: slopes 0, constant of outcome j log(n_j / n_base); iteration 0 is that log likelihood.
    Direction: H^-1 g. Step and stopping rule: the shared ones in ose/ml.py. Returns (B, H, lls, converged)."""
    N, k = X.shape
    J = Y.shape[1]
    B = np.zeros((k, J))
    B[-1] = np.log(Y.sum(axis=0) / n_base)
    ll = loglik(X, Y, B)
    lls = [ll]
    for _ in range(MAXITER):
        g, H = score_info(X, Y, B)
        D = np.linalg.solve(H, g).reshape(J, k).T
        s, (nll, _) = ML.step(lambda t: (loglik(X, Y, B + t * D), None), ll)
        B, prev, ll = B + s * D, ll, nll
        lls.append(ll)
        g, H = score_info(X, Y, B)
        if ML.converged(prev, ll, ML.nr_measure(g, H)):
            return B, H, lls, True
    return B, None, lls, False


def robust_vce(X, Y, B, H):
    """Sandwich H^-1 (sum_i s_i s_i') H^-1 times N/(N-1), s_i the observation's score (one cluster per row, as in
    logit's robust)."""
    N = X.shape[0]
    P = probabilities(X, B)[:, 1:]
    S = np.column_stack([X * (Y[:, a] - P[:, a])[:, None] for a in range(Y.shape[1])])
    Hi = np.linalg.inv(H)
    return N / (N - 1.0) * (Hi @ (S.T @ S) @ Hi)


def iteration_line(i, word, ll):
    """`Iteration 0:  Log pseudolikelihood = -123.45678  `: label 14 wide, `Log` capitalised (EX9SDT)."""
    return f"{f'Iteration {i}:':<14}Log {word} = {_lltext(ll):>10}  "


def _base_option(p):
    names = [name.lower() for name in p.options]
    if [n for n in names if n.startswith("b")] != ["base"]:
        raise Unsupported("mlogit requires the base outcome as base(#) (the spelling in the log; the default base and "
                          "other spellings are not pinned)")
    raw = str(p.options[next(n for n in p.options if n.lower() == "base")]).strip()
    try:
        value = float(raw)
    except ValueError as exc:
        raise Unsupported(f"mlogit, base({raw}) that is not a number") from exc
    return value


@command("mlogit")
def cmd_mlogit(it, rest):
    p = parse_standard(rest, using=False)
    if p.weight:
        raise Unsupported("mlogit with weights")
    base_value = _base_option(p)
    try:
        o = opt_lookup({k: v for k, v in p.options.items() if k.lower() != "base"}, "Robust VCE() NOLog")
    except StataError as e:
        raise Unsupported(f"mlogit option ({e.msg})")
    if "nolog" in o:
        raise Unsupported("mlogit, nolog (layout not in a log)")
    vce, clvar = _vce(o)
    if clvar is not None:
        raise Unsupported("mlogit with clustered covariance (not in a log)")
    ds = it.ds
    toks = p.varlist.split()
    if not toks:
        raise StataError("varlist required", 100)
    depvar = ds.find(toks[0]).name
    dv = ds.var(depvar)
    if dv.isstr:
        raise StataError("type mismatch", 109)
    if dv.vlabel and dv.vlabel in ds.value_labels:
        raise Unsupported("mlogit with a value-labelled outcome (panel headings not pinned)")
    terms = FV.parse(ds, " ".join(toks[1:]))
    if not terms:
        raise Unsupported("mlogit with no regressors")
    mask = FV.complete_cases(ds, [depvar] + FV.variables(terms), row_mask(it, p))
    rows = np.nonzero(mask)[0]
    N = len(rows)
    if N == 0:
        raise StataError("no observations", 2000)
    y = dv.data[rows].astype(np.float64)
    if np.any(y < 0) or np.any(y != np.floor(y)) or np.any(y > 1e9):
        raise Unsupported("mlogit with an outcome that is not a nonnegative integer")
    outcomes = np.unique(y)
    if outcomes.size < 2:
        raise Unsupported("mlogit with one outcome level (message not pinned)")
    if base_value not in outcomes:
        raise Unsupported("mlogit, base() naming a value the outcome does not take (message not pinned)")
    cols = FV.design(ds, terms, rows)
    rows_layout = panel_rows(it, cols)
    if rows_layout is None:
        raise Unsupported("mlogit with a factor of three or more levels, a labelled factor or an interaction "
                          "(panel layout not in a log)")
    others = [v for v in outcomes if v != base_value]
    Y = np.column_stack([(y == v).astype(np.float64) for v in others])
    X = np.column_stack([c.data for c in cols] + [np.ones(N)])
    N, k = X.shape
    J = len(others)
    if np.linalg.matrix_rank(X) < k:
        raise Unsupported("mlogit with collinear regressors (omission note not in a log)")
    try:
        B, H, lls, conv = newton(X, Y, float(np.sum(y == base_value)))
    except np.linalg.LinAlgError as exc:
        raise Unsupported("mlogit with singular information during the fit") from exc
    if not conv:
        raise Unsupported("mlogit did not converge (message not pinned)")
    if float(np.max(np.abs(B))) > MAX_COEF:
        raise Unsupported("mlogit with an extreme coefficient (possible separation; layout not pinned)")
    P = probabilities(X, B)
    for v in outcomes:
        mine = y == v
        col = 0 if v == base_value else 1 + others.index(v)
        if P[mine, col].min() > 1 - DETERMINED and P[~mine, col].max() < DETERMINED:
            raise Unsupported(f"mlogit with outcome {int(v)} completely determined by the regressors (not in a log)")
    V = np.linalg.inv(H) if vce is None else robust_vce(X, Y, B, H)
    ll, ll0 = lls[-1], lls[0]
    df_m = J * (k - 1)
    r2p = 1.0 - ll / ll0
    if vce is None:
        chi2 = 2.0 * (ll - ll0)
    else:
        slopes = [a * k + j for a in range(J) for j in range(k - 1)]
        bs = B.T.ravel()[slopes]
        chi2 = float(bs @ np.linalg.solve(V[np.ix_(slopes, slopes)], bs))   # Wald test that every slope is zero
    pchi = float(SS.chi2.sf(chi2, df_m))
    se = np.sqrt(np.diag(V)).reshape(J, k).T
    if not np.all(np.isfinite(se)) or np.any(se <= 0):
        raise Unsupported("mlogit with an invalid covariance")
    zc = SS.norm.ppf(0.975)

    def row(b, s):
        z = b / s
        return (b, s, z, 2 * SS.norm.sf(abs(z)), b - zc * s, b + zc * s)

    word = "likelihood" if vce is None else "pseudolikelihood"
    # Everything that can refuse runs before the first line is printed.
    log = [iteration_line(i, word, v) for i, v in enumerate(lls)]
    labels = [str(int(v)) for v in outcomes]
    w = name_width(it, cols, extra=labels + ["_cons"], depvar=depvar)
    it.print("")
    for line in log:
        it.print(line)
    it.print("")
    it.print(_hdr("Multinomial logistic regression", "Number of obs", f"{N:,}"))
    it.print(_hdr("", f"{'LR' if vce is None else 'Wald'} chi2({df_m})", f"{chi2:.2f}"))
    it.print(_hdr("", "Prob > chi2", f"{pchi:.4f}"))
    it.print(_hdr(f"Log {word} = {_lltext(ll)}", "Pseudo R2", f"{r2p:.4f}"))
    it.print("")
    panels = []
    for v, label in zip(outcomes, labels):
        if v == base_value:
            panels.append((label, None, None))
            continue
        a = others.index(v)
        panels.append((label, [row(B[j, a], se[j, a]) for j in range(k - 1)], row(B[-1, a], se[-1, a])))
    print_panels(it, depvar, cols, rows_layout, panels, None if vce is None else "Robust", w)

    names = [c.name for c in cols] + ["_cons"]
    it.e = {"cmd": "mlogit", "depvar": depvar, "N": float(N), "ll": ll, "ll_0": ll0, "r2_p": r2p,
            "chi2": chi2, "p": pchi, "df_m": float(df_m), "k_out": float(outcomes.size),
            "baseout": float(base_value), "ibaseout": float(list(outcomes).index(base_value) + 1),
            "converged": 1.0, "ic": float(len(lls) - 1), "k_eq": float(outcomes.size),
            # No `_b`/`V`: e(b) is a multi-equation vector whose column names are not pinned, so every generic
            # reader (_b[], matrix e(b), esttab, coefplot) refuses. margins reads the fit from `_mlogit`.
            "_mlogit": {"B": B, "V": V, "outcomes": outcomes, "base": base_value, "others": others,
                        "names": names},
            "_cols": cols, "_sample": mask, "_sample_epoch": ds.row_epoch, "_sample_ds": ds,
            "vce": "oim" if vce is None else vce, "chi2type": "LR" if vce is None else "Wald"}
    if vce is not None:
        it.e["vcetype"] = "Robust"
    it.r = {}
