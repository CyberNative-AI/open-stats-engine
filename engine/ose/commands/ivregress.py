"""Unweighted two-stage least squares with structural-residual HC0."""
import re
from textwrap import wrap

import numpy as np
from scipy import stats as SS

from .. import fvars as FV, missing as M
from ..errors import StataError, Unsupported
from ..interp import command
from ..syntax import parse_standard
from ..table import NUMW, display_rows, name_width, print_table
from .data import row_mask
from .estat_iv import RobustIVFit, first_tables, print_first_tables


def _terms(ds, varlist, *, factors=False):
    if "#" in varlist:
        raise Unsupported("ivregress with factor interactions")
    if any(token.startswith("c.") for token in varlist.split()):
        raise Unsupported("ivregress with explicit continuous factor notation")
    terms = FV.parse(ds, varlist)
    for term in terms:
        comp = term.comps[0]
        if comp.time is not None:
            raise Unsupported("ivregress with time-series operators")
        if comp.factor and not factors:
            raise Unsupported("ivregress with a factor among endogenous variables or excluded instruments")
        if comp.base is not None:
            raise Unsupported("ivregress with an explicit factor base")
    return terms


def _exogenous_design(ds, terms, rows):
    """Build fitted and display-only columns using the IV-specific factor base."""
    shown, notes = [], []
    found_empty_base = False
    nominal = 0
    for term in terms:
        comp = term.comps[0]
        if not comp.factor:
            shown.extend(FV.design(ds, [term], rows))
            nominal += 1
            continue

        data = ds.var(comp.var).data
        levels = np.unique(data[data < M.SYSMISS])
        nominal += len(levels)
        if np.any(levels < 0) or np.any(levels != np.floor(levels)):
            raise Unsupported(f"factor variable {comp.var} with negative or non-integer values")
        sample = data[rows]
        populated = np.unique(sample)
        FV.refuse_one_level(comp.var, populated)
        empty = set(levels) - set(populated)
        base = levels[0]
        omitted = None
        if base in empty:
            if found_empty_base:
                raise Unsupported("ivregress with more than one empty factor base")
            found_empty_base = True
            omitted = populated[-1]

        for level in levels:
            name = f"{int(level)}.{comp.var}"
            if level in empty:
                col = FV.Column(name, None, term, [level])
                col.status = "empty"
                notes.append(f"note: {name} identifies no observations in the sample")
            elif level == omitted:
                col = FV.Column(name, None, term, [level])
                notes.append(f"note: {name} omitted because of collinearity")
            elif level == base:
                continue
            else:
                col = FV.Column(name, (sample == level).astype(float), term, [level])
            col.omitted = col.data is None
            shown.append(col)
    return shown, notes, nominal


def _fit(y, x, z):
    if np.linalg.matrix_rank(x) != x.shape[1]:
        raise Unsupported("ivregress with collinear regressors")
    if np.linalg.matrix_rank(z) != z.shape[1]:
        raise Unsupported("ivregress with collinear instruments")
    basis, _ = np.linalg.qr(z, mode="reduced")
    h = basis @ (basis.T @ x)
    b, _, rank, _ = np.linalg.lstsq(h, y, rcond=None)
    if rank != x.shape[1]:
        raise Unsupported("ivregress with an underidentified projected design")

    residuals = y - x @ b
    q, r = np.linalg.qr(h, mode="reduced")
    # Solve with R instead of forming the inverse of H'H.
    influence = np.linalg.solve(r, q.T) * residuals
    covariance = influence @ influence.T
    rss = residuals @ residuals
    tss = np.sum((y - y.mean()) ** 2)
    if not np.isfinite(tss) or tss <= 0:
        raise Unsupported("ivregress with undefined total sum of squares")
    slopes = b[:-1]
    chi2 = float(slopes @ np.linalg.solve(covariance[:-1, :-1], slopes))
    return b, covariance, chi2, float(1 - rss / tss), float(np.sqrt(rss / len(y))), basis, h, residuals


def _footer(instrumented, instruments, limit):
    lines = []
    for prefix, names in (("Instrumented:", instrumented), ("Instruments:", instruments)):
        lines.extend(wrap(names, width=limit, initial_indent=f"{prefix:<15}",
                          subsequent_indent=" " * 15, break_long_words=False, break_on_hyphens=False))
    return tuple(lines)


def _print_header(it, n, df_m, chi2, r2, rmse):
    it.print()
    rows = [("Number of obs", f"{n:,}"), (f"Wald chi2({df_m})", f"{chi2:.2f}"),
            ("Prob > chi2", f"{SS.chi2.sf(chi2, df_m):.4f}"),
            ("R-squared", f"{r2:.4f}"), ("Root MSE", f"{rmse:.3f}")]
    heading = "Instrumental variables (2SLS) regression"
    for label, value in rows:
        it.print(f"{heading:<50}{label:<16}={value:>11}")
        heading = ""
    it.print()


@command("ivregress")
def cmd_ivregress(it, rest):
    try:
        parsed = parse_standard(rest, using=False)
    except StataError as exc:
        raise Unsupported(f"ivregress syntax ({exc.msg})") from exc
    options = parsed.options
    first = options.pop("first", None)
    if first is not None and first is not True:
        raise Unsupported("ivregress first requires the bare option")
    vce = options.get("vce")
    if options != {"robust": True} and not (
        options.keys() == {"vce"} and isinstance(vce, str) and vce.strip().lower() == "robust"
    ):
        raise Unsupported("ivregress requires robust or vce(robust), optionally with first")
    if parsed.weight or parsed.exp is not None:
        raise Unsupported("ivregress with weights or an expression")

    words = parsed.varlist.split(None, 1)
    if not words or words[0] != "2sls":
        raise Unsupported("ivregress requires 2sls")
    match = re.fullmatch(r"([^()]+)\(([^()=]+)=([^()=]+)\)([^()]*)", words[1] if len(words) == 2 else "")
    if not match or not all(match[group].strip() for group in (1, 2, 3)):
        raise Unsupported("ivregress requires depvar [exog] (endog = instruments) [exog]")

    ds = it.ds
    depvar, *before = match[1].split()
    outcome = ds.find(depvar)
    if outcome.isstr:
        raise StataError("type mismatch", 109)
    exogenous = _terms(ds, " ".join(before + match[4].split()), factors=True)
    endogenous = _terms(ds, match[2])
    excluded = _terms(ds, match[3])
    variables = [outcome.name, *FV.variables(exogenous + endogenous + excluded)]
    mask = FV.complete_cases(ds, variables, row_mask(it, parsed))
    rows = np.flatnonzero(mask)
    if not len(rows):
        raise StataError("no observations", 2000)

    d_cols = FV.design(ds, endogenous, rows)
    q_cols = FV.design(ds, excluded, rows)
    w_shown, notes, nominal = _exogenous_design(ds, exogenous, rows)
    w_cols = [col for col in w_shown if not col.omitted]
    x_cols = d_cols + w_cols
    cons = np.ones(len(rows))
    x = np.column_stack([*(col.data for col in x_cols), cons])
    z = np.column_stack([*(col.data for col in w_cols), cons, *(col.data for col in q_cols)])
    if len(rows) <= x.shape[1]:
        raise StataError("insufficient observations", 2001)
    if len(q_cols) < len(d_cols):
        raise Unsupported("ivregress with fewer excluded instruments than endogenous variables")
    y = outcome.data[rows]
    try:
        b, covariance, chi2, r2, rmse, z_basis, projected_x, residuals = _fit(y, x, z)
    except np.linalg.LinAlgError as exc:
        raise Unsupported("ivregress with a singular fit or covariance") from exc
    if (not np.isfinite([chi2, r2, rmse]).all() or chi2 < 0
            or not np.isfinite(covariance).all() or np.any(covariance.diagonal() <= 0)):
        raise Unsupported("ivregress with invalid test statistics or standard errors")
    se = np.sqrt(covariance.diagonal())
    stat = b / se
    margin = SS.norm.ppf(0.975) * se
    stats = list(zip(b, se, stat, 2 * SS.norm.sf(abs(stat)), b - margin, b + margin))
    if not np.isfinite(stats).all():
        raise Unsupported("ivregress coefficient table outside the numeric range")

    shown = d_cols + w_shown
    fitted_stats = dict(zip(x_cols, stats))
    width = name_width(it, shown, depvar=outcome.name, legacy=True)
    display_rows(it, shown, namew=width, legacy=True)  # validate labels before emitting notes
    instrumented = " ".join(col.name for col in d_cols)
    instruments = " ".join(col.name for col in w_cols + q_cols)
    # The open witness wraps the footer at 86 columns under an 87-column table
    # (log 7161797, every block). A fixed 86, the table width less one and the
    # line size are all consistent with it; print only when they wrap alike.
    footers = {_footer(instrumented, instruments, limit)
               for limit in {86, width + NUMW - 1, min(86, it.linesize())}}
    if len(footers) != 1:
        raise Unsupported("ivregress instrument list wrap at this table width or line size")
    footer = footers.pop()

    fit = RobustIVFit(y, x, z, z_basis, projected_x, residuals,
                      tuple(col.name for col in d_cols), nominal + len(q_cols) + 1)
    if first:
        first_shown = w_shown + q_cols
        try:
            tables = first_tables(it, fit, first_shown)
        except np.linalg.LinAlgError as exc:
            raise Unsupported("ivregress first with a singular covariance") from exc
    for note in notes:
        it.print_wrapped(note)
    if first:
        print_first_tables(it, first_shown, tables)
    df_m = len(x_cols)
    _print_header(it, len(rows), df_m, chi2, r2, rmse)
    print_table(it, outcome.name, shown, [fitted_stats.get(col) for col in shown], stats[-1], "Robust",
                stat="z", legacy=True, namew=width)
    for line in footer:
        it.print(line)

    k = x.shape[1]
    it.e = {"cmd": "ivregress", "model": "2sls", "depvar": outcome.name, "vce": "robust",
            "vcetype": "Robust", "instd": instrumented, "insts": instruments,
            "N": float(len(rows)), "k": float(k), "rank": float(k), "chi2": chi2, "df_m": float(df_m),
            "r2": r2, "rmse": rmse, "_b": b, "V": covariance, "_cols": x_cols,
            "_colnames": [col.name for col in x_cols] + ["_cons"],
            "_sample": mask, "_sample_epoch": ds.row_epoch, "_sample_ds": ds, "_iv_fit": fit}
    it.r = {}
