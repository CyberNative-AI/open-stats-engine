"""The spatial HAC commands and their legacy coefficient table."""
import numpy as np
from scipy import stats

from .. import fvars as fv
from .. import hdfe
from ..errors import StataError, Unsupported
from ..interp import command
from ..syntax import parse_standard
from ..table import name_width, print_table
from .data import row_mask

REQUIRED = ("lat", "lon", "timevar", "panelvar", "distcutoff")
OPTIONS = {*REQUIRED, "lagcutoff"}
PAIR_BATCH = 256
OPTION_ECHOES = {"bartlett": 30, "dropvar": 30}


def _cutoff(value, name):
    if value is True:
        raise StataError(f"{name}() requires a number", 198)
    try:
        number = float(value)
    except ValueError:
        raise StataError(f"{name}() requires a number", 198) from None
    if not np.isfinite(number) or (name == "distcutoff" and number <= 0):
        raise StataError(f"invalid {name}()", 198)
    if name == "lagcutoff" and (number < 0 or not number.is_integer()):
        raise StataError("lagcutoff() requires a nonnegative integer", 198)
    return number


def _groups(values):
    order = np.argsort(values, kind="stable")
    return np.split(order, np.flatnonzero(np.diff(values[order])) + 1)


def _covariance(influence, latitude, longitude, period, unit, distance, lag, fixed):
    """Sum score-pair products in time and panel blocks, with bounded work arrays."""
    k = influence.shape[1]
    covariance = np.zeros((k, k))
    for time_rows in _groups(period):
        lat, lon = latitude[time_rows], longitude[time_rows]
        lon_scale = 111 * np.cos(np.deg2rad(lat))
        for start in range(0, len(time_rows), PAIR_BATCH):
            batch = slice(start, start + PAIR_BATCH)
            km = np.hypot(111 * (lat[batch, None] - lat),
                          lon_scale[batch, None] * (lon[batch, None] - lon))
            weight = np.maximum(0, 1 - km / distance) if fixed else km <= distance
            covariance += influence[time_rows[batch]].T @ (weight @ influence[time_rows])
    if lag:
        for panel_rows in _groups(unit):
            time = period[panel_rows]
            for start in range(0, len(panel_rows), PAIR_BATCH):
                batch = slice(start, start + PAIR_BATCH)
                gap = np.abs(time[batch, None] - time)
                inside = (gap > 0) & (gap <= lag)
                if not fixed and inside.any():
                    # Two published revisions weight these pairs differently
                    # and no open log shows which one a least-squares fit used.
                    raise Unsupported("ols_spatial_HAC with panel pairs inside lagcutoff() "
                                      "(serial weights differ by package revision; no witness)")
                # The fixed-effects witness uses the pre-2018 serial formula.
                weight = np.where(inside, (1 - gap) / (lag + 1), 0.0)
                covariance += influence[panel_rows[batch]].T @ (weight @ influence[panel_rows])
    # The reference-latitude distance is directional. Both orientations enter.
    return (covariance + covariance.T) / 2


def _fit(values, latitude, longitude, period, unit, distance, lag, fixed):
    if fixed:
        within, _ = hdfe.Absorber([hdfe.codes(unit), hdfe.codes(period)]).partial(values)
        y, X = within[:, 0], within[:, 1:]
    else:
        y, X = values[:, 0], values[:, 1:]
    n, k = X.shape
    if n <= k:
        raise StataError("insufficient observations", 2001)
    # Scale by the original columns so almost entirely absorbed regressors
    # cannot look well conditioned simply because they are close to zero.
    scale = np.linalg.norm(values[:, 1:], axis=0)
    if not np.all(np.isfinite(scale) & (scale > 0)):
        raise Unsupported("spatial HAC with zero or nonfinite regressors")
    design = X / scale
    Q, R = np.linalg.qr(design)
    singular = np.linalg.svd(R, compute_uv=False)
    if singular[-1] <= 32 * max(n, k) * np.finfo(float).eps * singular[0]:
        raise Unsupported("spatial HAC with collinear regressors")
    projected = Q.T @ y
    b = np.linalg.solve(R, projected) / scale
    residual = y - Q @ projected
    influence = np.linalg.solve(R, (Q * residual[:, None]).T).T / scale
    variance = _covariance(influence, latitude, longitude, period, unit, distance, lag, fixed)
    if not np.isfinite(variance).all() or not np.all(np.diag(variance) > 0):
        raise Unsupported("spatial HAC with nonpositive or nonfinite coefficient variance")
    return b, variance


def _conley(it, rest, fixed):
    p = parse_standard(rest)
    if p.weight:
        raise Unsupported("spatial HAC with weights")
    unknown = p.options.keys() - OPTIONS
    if unknown:
        option = min(unknown)
        count = OPTION_ECHOES.get(option)
        evidence = f" ({count} Dataverse census echoes)" if count else ""
        raise Unsupported(f"spatial HAC option {option}{evidence}")
    missing = [opt for opt in REQUIRED if opt not in p.options or p.options[opt] is True]
    if missing:
        raise StataError(f"option {missing[0]}() required", 198)
    if p.exp is not None or p.using is not None or any(ch in p.varlist for ch in "#.()[]"):
        raise Unsupported("spatial HAC requires a plain regressor varlist")
    tokens = p.varlist.split()
    if len(tokens) < 2:
        raise StataError("dependent variable and regressors required", 102)
    distance = _cutoff(p.options["distcutoff"], "distcutoff")
    lag = _cutoff(p.options.get("lagcutoff", "0"), "lagcutoff")
    ds = it.ds
    depvar = ds.find(tokens[0]).name
    names = list(dict.fromkeys(ds.expand_varlist(tokens[1:])))
    keys = [ds.find(p.options[opt].strip()).name for opt in REQUIRED[:4]]
    variables = [depvar, *names, *keys]
    if any(ds.var(name).isstr for name in variables):
        raise StataError("type mismatch", 109)
    sample = fv.complete_cases(ds, variables, row_mask(it, p))
    rows = np.flatnonzero(sample)
    if not len(rows):
        raise StataError("no observations", 2000)
    values = np.column_stack([ds.var(name).data[rows] for name in [depvar, *names]])
    latitude, longitude, period, unit = (ds.var(name).data[rows] for name in keys)
    if not np.isfinite(values).all() or not np.isfinite([latitude, longitude, period, unit]).all():
        raise Unsupported("spatial HAC with nonfinite inputs")
    if fixed:
        # The fixed-effects command removes panel-invariant controls. The
        # log's time-indicator models keep numerically spurious coefficients
        # for absorbed terms, so those designs stop instead.
        time_groups = _groups(period)
        predictors = values[:, 1:]
        varies = np.any(predictors != predictors[0], axis=0)
        time_constant = np.logical_and.reduce([
            np.all(predictors[group] == predictors[group[0]], axis=0) for group in time_groups
        ])
        if np.any(time_constant & varies):
            raise Unsupported("spatial HAC with regressors collinear with the time effects")
        panel_constant = np.logical_and.reduce([
            np.all(predictors[group] == predictors[group[0]], axis=0) for group in _groups(unit)
        ])
        if panel_constant.all():
            raise Unsupported("spatial HAC with all regressors collinear with the fixed effects")
        names = [name for name, absorbed in zip(names, panel_constant) if not absorbed]
        values = values[:, np.r_[True, ~panel_constant]]
    b, variance = _fit(values, latitude, longitude, period, unit, distance, lag, fixed)
    df = len(rows) - len(b)
    se = np.sqrt(np.diag(variance))
    t = b / se
    pval = 2 * stats.t.sf(np.abs(t), df)
    halfwidth = stats.t.ppf(.975, df) * se
    result = np.column_stack([b, se, t, pval, b - halfwidth, b + halfwidth])
    if not np.isfinite(result).all():
        raise Unsupported("spatial HAC with nonfinite coefficient statistics")

    cols = fv.design(ds, fv.parse(ds, " ".join(names)), rows)
    width = name_width(it, cols, depvar=depvar, legacy=True)
    it.print(" ")
    it.print("OLS REGRESSION")
    it.print(" ")
    it.print("SE CORRECTED FOR CROSS-SECTIONAL SPATIAL DEPENDANCE")
    it.print("             AND PANEL-SPECIFIC SERIAL CORRELATION")
    it.print(" ")
    it.print_wrapped(f"DEPENDANT VARIABLE: {depvar}")
    it.print_wrapped(f"INDEPENDANT VARIABLES:  {' '.join(names)}")
    it.print(" ")
    it.print(f"SPATIAL CORRELATION KERNAL CUTOFF: {distance:g} KM")
    if fixed:
        it.print("(NOTE: LINEAR BARTLETT WINDOW USED FOR SPATIAL KERNAL)")
    it.print(f"SERIAL CORRELATION KERNAL CUTOFF: {lag:g} PERIODS")
    print_table(it, depvar, cols, result, None, None, legacy=True, namew=width)
    if fixed:
        # The fixed-effects program changes to a scratch folder and back; changing back prints the working
        # directory, as `cd` does. Every witnessed reg2hdfespatial block ends with that line; no ols_spatial_HAC does.
        it.print(it.cwd)
    it.e = {"cmd": "reg2hdfespatial" if fixed else "ols_spatial_HAC", "depvar": depvar,
            "_b": b, "V": variance, "N": float(len(rows)), "df_r": float(df), "_colnames": names}


@command("ols_spatial_HAC")
def cmd_ols_spatial_hac(it, rest):
    _conley(it, rest, fixed=False)


@command("reg2hdfespatial")
def cmd_reg2hdfespatial(it, rest):
    _conley(it, rest, fixed=True)
