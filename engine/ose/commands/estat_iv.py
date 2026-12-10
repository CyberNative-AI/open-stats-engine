"""First-stage tables and postestimation tests for robust 2SLS."""

from dataclasses import dataclass

import numpy as np
from scipy import linalg, stats as SS

from ..errors import Unsupported
from ..interp import command
from ..syntax import parse_standard
from ..table import display_rows, name_width, print_table


def _project(basis, values):
    return basis @ (basis.T @ values)


def _without(basis, values):
    return values - _project(basis, values)


def _basis(design):
    return np.linalg.qr(design, mode="reduced")[0]


@dataclass(frozen=True)
class RobustIVFit:
    y: np.ndarray
    x: np.ndarray
    z: np.ndarray
    z_basis: np.ndarray
    projected_x: np.ndarray
    residuals: np.ndarray
    endogenous: tuple[str, ...]
    nominal_slots: int

    @property
    def d(self):
        return self.x[:, :len(self.endogenous)]

    @property
    def w(self):
        return self.x[:, len(self.endogenous):]

    @property
    def q(self):
        return self.z[:, self.w.shape[1]:]


def _first_table_hc1(n, nominal_slots):
    if n <= nominal_slots:
        raise Unsupported("ivregress first without positive nominal residual degrees of freedom")
    return n / (n - nominal_slots)


def _firststage_summary_hc1(n, instrument_rank):
    return n / (n - instrument_rank)


def _endogenous_regression_hc1(n, augmented_rank):
    return n / (n - augmented_rank)


def _shea_adjusted(values, n, nominal_slots):
    df = n - nominal_slots + 1
    if df <= 0:
        raise Unsupported("estat firststage without positive Shea adjustment degrees of freedom")
    return 1 - (1 - values) * (n - 1) / df


def _quadratic(coef, gram, label):
    if not np.isfinite(gram).all() or np.linalg.matrix_rank(gram, hermitian=True) != len(coef):
        raise Unsupported(f"{label} with a singular covariance or score Gram")
    try:
        value = float(coef @ np.linalg.solve(gram, coef))
    except np.linalg.LinAlgError as exc:
        raise Unsupported(f"{label} with a singular covariance or score Gram") from exc
    if not np.isfinite(value) or value < 0:
        raise Unsupported(f"{label} with an invalid test statistic")
    return value


def _first_stages(fit):
    n, rank = fit.z.shape
    if n <= rank:
        raise Unsupported("ivregress first stage without positive residual degrees of freedom")

    # The fitted IV design stores [W, _cons (within W), Q]. Printed tables put _cons last.
    design = np.column_stack((fit.w[:, :-1], fit.q, fit.w[:, -1]))
    basis, triangular = np.linalg.qr(design, mode="reduced")
    inverse = linalg.solve_triangular(triangular, basis.T)
    b = inverse @ fit.d
    residual = fit.d - design @ b
    influence = inverse * residual.T[:, None, :]
    hc0 = influence @ influence.transpose(0, 2, 1)
    rss = np.sum(residual**2, axis=0)
    tss = np.sum((fit.d - fit.d.mean(axis=0))**2, axis=0)
    if np.any(tss <= 0):
        raise Unsupported("ivregress first stage with undefined total sum of squares")
    r2 = 1 - rss / tss
    adjusted = 1 - (1 - r2) * (n - 1) / (n - rank)
    return b.T, hc0, rss, r2, adjusted


def first_tables(it, fit, shown):
    n, rank = fit.z.shape
    df_m, df_r = rank - 1, n - rank
    b, hc0, rss, r2, adjusted = _first_stages(fit)
    covariance = hc0 * _first_table_hc1(n, fit.nominal_slots)
    se = np.sqrt(np.diagonal(covariance, axis1=1, axis2=2))
    if not np.isfinite(se).all() or np.any(se <= 0):
        raise Unsupported("ivregress first with invalid standard errors")
    stat = b / se
    span = SS.t.ppf(.975, df_r) * se
    cells = np.stack((b, se, stat, 2 * SS.t.sf(abs(stat), df_r), b - span, b + span), axis=2)
    if not np.isfinite(cells).all():
        raise Unsupported("ivregress first coefficient table outside the numeric range")

    fitted = [col for col in shown if not col.omitted]
    tables = []
    for j, depvar in enumerate(fit.endogenous):
        width = name_width(it, shown, depvar=depvar, legacy=True)
        display_rows(it, shown, namew=width, legacy=True)
        model_f = _quadratic(b[j, :-1], covariance[j, :-1, :-1], "ivregress first model F") / df_m
        model_p = SS.f.sf(model_f, df_m, df_r)
        headings = [("Number of obs", f"{n:,}"),
                    (f"F({df_m:4d},{df_r:7d})", f"{model_f:.2f}"),
                    ("Prob > F", f"{model_p:.4f}"),
                    ("R-squared", f"{r2[j]:.4f}"),
                    ("Adj R-squared", f"{adjusted[j]:.4f}"),
                    ("Root MSE", f"{np.sqrt(rss[j] / df_r):.4f}")]
        cell_by_col = dict(zip(fitted, cells[j, :-1], strict=True))
        tables.append((depvar, width, headings, [cell_by_col.get(col) for col in shown], cells[j, -1]))
    return tables


def print_first_tables(it, shown, tables):
    it.print()
    it.print("First-stage regressions")
    it.print("-----------------------")
    for depvar, width, headings, cells, constant in tables:
        it.print()
        for label, value in headings:
            it.print(f"{'':48}{label:<18}={value:>11}")
        it.print()
        print_table(it, depvar, shown, cells, constant, "Robust", legacy=True, namew=width)
    it.print()


def _score(moments, label):
    return _quadratic(moments.sum(axis=0), moments.T @ moments, label)


def _endogenous_score(fit):
    basis = _basis(fit.x)
    e = _without(basis, fit.y)
    first_residuals = _without(fit.z_basis, fit.d)
    a = _without(basis, first_residuals)
    return _score(a * e[:, None], "estat endogenous robust score")


def _endogenous_f(fit):
    first_residuals = _without(fit.z_basis, fit.d)
    aug = np.column_stack((fit.x, first_residuals))
    n, rank = aug.shape
    if n <= rank or np.linalg.matrix_rank(aug) != rank:
        raise Unsupported("estat endogenous with a rank-deficient augmented model or no residual degrees of freedom")
    p = fit.d.shape[1]
    basis, triangular = np.linalg.qr(aug, mode="reduced")
    b = linalg.solve_triangular(triangular, basis.T @ fit.y)
    e = fit.y - aug @ b
    # The last p rows of the triangular inverse are the influence for the residual coefficients.
    influence = linalg.solve_triangular(triangular[-p:, -p:], basis.T[-p:]) * e
    cov = (influence @ influence.T) * _endogenous_regression_hc1(n, rank)
    return _quadratic(b[-p:], cov, "estat endogenous robust regression F") / p, n - rank


def _overid_score(fit):
    df = fit.q.shape[1] - fit.d.shape[1]
    if df <= 0:
        raise Unsupported("estat overid without overidentifying restrictions")
    # Choose q-p independent residualized excluded columns, even if a particular
    # subset of them is collinear with the instrumented regressors.
    r = _without(_basis(fit.projected_x), fit.q)
    _, triangular, pivots = linalg.qr(r, mode="economic", pivoting=True)
    if np.linalg.matrix_rank(triangular[:df, :df]) != df:
        raise Unsupported("estat overid with deficient residualized instruments")
    return _score(r[:, pivots[:df]] * fit.residuals[:, None], "estat overid"), df


def _partial_r2(fit):
    w_basis = _basis(fit.w)
    d = _without(w_basis, fit.d)
    q = _without(w_basis, fit.q)
    predicted = _project(_basis(q), d)
    partial = np.sum(predicted**2, axis=0) / np.sum(d**2, axis=0)
    # The diagonal of (D'D)^(-1) is the inverse of each column's residual
    # sum of squares after projecting out the other endogenous columns.
    def inverse_gram_diagonal(values):
        _, triangular = np.linalg.qr(values, mode="reduced")
        inverse = linalg.solve_triangular(triangular, np.eye(values.shape[1]))
        return np.sum(inverse**2, axis=1)
    shea = inverse_gram_diagonal(d) / inverse_gram_diagonal(predicted)
    return partial, shea


def _print_endogenous(it, fit):
    score = _endogenous_score(fit)
    f, df_r = _endogenous_f(fit)
    p = fit.d.shape[1]
    it.print()
    it.print("  Tests of endogeneity")
    it.print("  Ho: variables are exogenous")
    it.print()
    it.print(f"  {f'Robust score chi2({p})':<32}= {score:>8.6g}  (p = {SS.chi2.sf(score, p):.4f})")
    it.print(f"  {f'Robust regression F({p},{df_r})':<32}= {f:>8.6g}  (p = {SS.f.sf(f, p, df_r):.4f})")


def _print_firststage(it, fit):
    n, rank = fit.z.shape
    q, df = fit.q.shape[1], n - rank
    b, hc0, _, r2, adjusted = _first_stages(fit)
    partial, shea = _partial_r2(fit)
    shea_adj = _shea_adjusted(shea, n, fit.nominal_slots)
    if not np.isfinite([partial, shea, shea_adj]).all():
        raise Unsupported("estat firststage with undefined partial R-squared")
    idx = slice(-q - 1, -1)
    hc1 = _firststage_summary_hc1(n, rank)
    tests = [_quadratic(coef[idx], cov[idx, idx] * hc1, "estat firststage excluded-instrument F") / q
             for coef, cov in zip(b, hc0, strict=True)]

    it.print()
    it.print("  First-stage regression summary statistics")
    it.print("  " + "-" * 74)
    it.print("               |            Adjusted      Partial       Robust")
    it.print(f"      Variable |   R-sq.       R-sq.        R-sq.    {f'F({q},{df})':>10}   Prob > F")
    it.print("  -------------+" + "-" * 60)
    for name, r, adj, part, f in zip(fit.endogenous, r2, adjusted, partial, tests, strict=True):
        it.print(f"  {name:>12} |{r:8.4f}{adj:12.4f}{part:13.4f}{f:>14.6g}{SS.f.sf(f, q, df):10.4f}")
    it.print("  " + "-" * 74)
    it.print()
    it.print()
    it.print("  Shea's partial R-squared")
    it.print("  " + "-" * 50)
    it.print("               |     Shea's             Shea's")
    it.print("      Variable |  Partial R-sq.   Adj. Partial R-sq.")
    it.print("  -------------+" + "-" * 36)
    for name, value, adj in zip(fit.endogenous, shea, shea_adj, strict=True):
        it.print(f"  {name:>12} |{value:11.4f}{adj:20.4f}")
    it.print("  " + "-" * 50)
    it.print()


def _print_overid(it, fit):
    stat, df = _overid_score(fit)
    it.print()
    it.print("  Test of overidentifying restrictions:")
    it.print()
    it.print(f"  {f'Score chi2({df})':<23}= {stat:>8.6g}  (p = {SS.chi2.sf(stat, df):.4f})")


_ESTAT = {
    ("endogenous", ()): _print_endogenous,
    ("firststage", ("all",)): _print_firststage,
    ("overid", ()): _print_overid,
}


@command("estat")
def cmd_estat_iv(it, rest):
    parsed = parse_standard(rest, using=False)
    handler = _ESTAT.get((parsed.varlist, tuple(parsed.options)))
    if (handler is None or parsed.if_ is not None or parsed.in_ is not None
            or parsed.weight or parsed.exp is not None or not all(v is True for v in parsed.options.values())):
        raise Unsupported("estat requires endogenous, firststage with all, or overid")
    fit = it.e.get("_iv_fit")
    if (it.e.get("cmd") != "ivregress" or not isinstance(fit, RobustIVFit)
            or it.e.get("_sample_ds") is not it.ds or it.e.get("_sample_epoch") != it.ds.row_epoch):
        raise Unsupported("estat requires active robust ivregress results for the current sample")
    try:
        handler(it, fit)
    except np.linalg.LinAlgError as exc:
        raise Unsupported("estat with a singular IV diagnostic") from exc
    it.r = {}
