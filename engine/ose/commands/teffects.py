"""Average treatment effects for the matching and weighting forms in the 5T2U2K Appendix, and AIPW with
linear outcome covariates (GCQXOQ witness, docs/estimators/teffects.md)."""
import re

import numpy as np
from scipy.special import expit
from scipy.stats import norm

from .. import fvars as FV, ml
from ..errors import StataError, Unsupported
from ..interp import command
from ..syntax import parse_options, parse_standard
from ..table import NUMW, abbrev, coef_line, memory_names
from .data import row_mask
from .logit import _ll

METHODS = {
    "psmatch": ("propensity-score matching", "matching"),
    "ipw": ("inverse-probability weights", "weighted mean"),
    "aipw": ("augmented IPW", "linear by ML"),
}
TIE_TOL = 1e-10
Z_975 = norm.ppf(0.975)
EQUATIONS = re.compile(r"([A-Za-z]+)\s*\(([^()]*)\)\s*\(([^()]*)\)")
NEIGHBORS = re.compile(r"\s*([12])\s*")
# The smallest min(p, 1 - p) among the 60 GCQXOQ fits is 7.04e-5. Weights beyond 1/7e-5 are not witnessed.
PROPENSITY_FLOOR = 7e-5


class _Unread:
    """Every public e() key is unavailable for a plot-only fit."""

    def __contains__(self, name):
        return True

    def __getitem__(self, name):
        return "teffects results can only be plotted with coefplot"


def _equation(text, role):
    """Split one model equation into its variable names, refusing any equation option by name."""
    names, comma, option = text.partition(",")
    if comma and option.strip():
        raise Unsupported(f"teffects {role}-model option {option.strip()} is unsupported")
    names = names.split()
    if not names or not names[0].isidentifier():
        raise Unsupported("teffects requires outcome and treatment variable names")
    return names


def _options(method, text):
    count = 1
    seen = re.findall(r"[A-Za-z_]\w*", re.sub(r"\([^()]*\)", "", text))
    for name, value in parse_options(text).items():
        if name.lower().startswith("vce") or name.lower() == "robust":
            raise Unsupported("teffects vce() is unsupported")
        if name != "nn":
            raise Unsupported(f"teffects option {name} is unsupported")
        if method != "psmatch":
            raise Unsupported("teffects supports nn() only with psmatch")
        nn = NEIGHBORS.fullmatch(value) if isinstance(value, str) else None
        if nn is None or seen.count("nn") > 1:
            raise Unsupported("teffects supports only nn(1) or nn(2), given once")
        count = int(nn[1])
    return count


def _syntax(rest):
    p = parse_standard(rest, using=False)
    if p.weight:
        raise Unsupported("teffects weights are unsupported")
    form = EQUATIONS.fullmatch(p.varlist.strip()) if p.exp is None else None
    if form is None:
        raise Unsupported("teffects requires a method and two model equations")
    method = form[1]
    if method not in METHODS:
        raise Unsupported(f"teffects {method} is unsupported")
    outcome, treatment = _equation(form[2], "outcome"), _equation(form[3], "treatment")
    if len(outcome) > 1 and method != "aipw":
        raise Unsupported(f"teffects {method} outcome covariates are unsupported")
    if any("." in name or "#" in name for name in outcome):
        raise Unsupported("teffects factor variables in the outcome equation are unsupported")
    return method, outcome, treatment, _options(method, p.opt_text), p


def _design(ds, terms, rows):
    columns = FV.design(ds, terms, rows)
    return np.column_stack([*(col.data for col in columns), np.ones(len(rows))])


def _sample(ds, mask, outcome, treatment):
    """Complete cases on every model variable, inside the if/in qualifier."""
    depvar, treatvar = ds.find(outcome[0]), ds.find(treatment[0])
    xterms = FV.parse(ds, " ".join(treatment[1:]))
    zterms = FV.parse(ds, " ".join(outcome[1:]))
    variables = [depvar.name, treatvar.name, *FV.variables(xterms), *FV.variables(zterms)]
    if any(ds.var(name).isstr for name in variables):
        raise StataError("type mismatch", 109)
    rows = np.flatnonzero(FV.complete_cases(ds, variables, mask))
    if not rows.size:
        raise StataError("no observations", 2000)
    y = depvar.data[rows].astype(float)
    t = treatvar.data[rows]
    levels = np.unique(t)
    if len(levels) > 2:
        raise Unsupported(f"teffects supports only a binary treatment coded 0 and 1, not {len(levels)} levels")
    if not np.array_equal(levels, (0, 1)):
        raise Unsupported("teffects requires both treatment levels, coded 0 and 1")
    treated = t == 1
    z = _design(ds, zterms, rows)
    for arm, label in ((False, "control"), (True, "treated")):
        # No witnessed fit omits an outcome covariate, so a collinear arm design is refused, not reduced.
        if np.linalg.matrix_rank(z[treated == arm]) < z.shape[1]:
            raise Unsupported(f"teffects outcome design is rank deficient in the {label} arm")
    return depvar.name, treatvar.name, y, treated, _design(ds, xterms, rows), z


def _propensity(x, treated):
    """Solve the treatment likelihood more tightly than its printed logit trace requires."""
    if np.linalg.matrix_rank(x) < x.shape[1]:
        raise Unsupported("teffects treatment design is rank deficient")
    b = np.zeros(x.shape[1])
    rate = treated.mean()
    b[-1] = np.log(rate / (1 - rate))
    previous = np.inf
    for _ in range(100):
        eta = x @ b
        p, q = expit(eta), expit(-eta)
        residual = np.where(treated, q, -p)
        information = x.T @ ((p * q)[:, None] * x)
        direction = np.linalg.solve(information, x.T @ residual)
        movement = np.max(np.abs(x @ direction))
        # Newton contracts quadratically, so a step that stops shrinking below 1e-9 has reached the rounding floor
        # of the score sum. One GCQXOQ fit (about twenty thousand rows) settles between 3e-13 and 3e-12 and never reaches 1e-13.
        if movement < 1e-13 or (movement < 1e-9 and movement >= previous):
            if np.any((p <= 0) | (p >= 1)):
                break
            return p, information, residual
        step = 1.0
        if movement > 1e-3:
            step, _ = ml.step(lambda a: (_ll(treated, eta + a * (x @ direction)), None),
                              _ll(treated, eta), expand=False)
        b += step * direction
        previous = movement
    raise Unsupported("teffects could not fit a finite treatment logit")


def _neighbors(score, indices, focal, count):
    """Find all donors within the kth distance plus the tie tolerance."""
    pos = np.searchsorted(score, focal)
    near = score[max(0, pos - count):pos + count]
    cutoff = np.partition(np.abs(near - focal), count - 1)[count - 1] + TIE_TOL
    lower = score.searchsorted(np.nextafter(focal - cutoff, -np.inf))
    upper = score.searchsorted(np.nextafter(focal + cutoff, np.inf), side="right")
    return indices[lower:upper][np.abs(score[lower:upper] - focal) <= cutoff]


def _matching(y, treated, x, p, information, count):
    arms = [np.flatnonzero(treated == arm) for arm in (False, True)]
    if min(map(len, arms)) < 2:
        raise Unsupported("teffects psmatch needs at least two observations per treatment arm")
    orders = [arm[np.argsort(p[arm], kind="stable")] for arm in arms]
    scores = [p[order] for order in orders]
    n = len(y)
    contrast, local_variance, sizes = np.empty(n), np.empty(n), np.empty(n, dtype=int)
    reuse, squared_weights = np.zeros(n), np.zeros(n)
    covariate_adjustment = np.zeros(x.shape[1])
    for i, focal in enumerate(p):
        arm = int(treated[i])
        other = 1 - arm
        donor = _neighbors(scores[other], orders[other], focal, count)
        sizes[i] = len(donor)
        weight = 1 / sizes[i]
        reuse[donor] += weight
        squared_weights[donor] += weight**2
        contrast[i] = (2 * arm - 1) * (y[i] - y[donor].mean())

        # The focal row is eligible when estimating the variance in its own arm.
        for group, multiplier in enumerate((focal, 1 - focal)):
            local = _neighbors(scores[group], orders[group], focal, 2)
            dy = y[local] - y[local].mean()
            covariate_adjustment += multiplier * (dy @ (x[local] - x[local].mean(axis=0))) / (len(local) - 1)
            if group == arm:
                local_variance[i] = dy @ dy / (len(local) - 1)

    ate = contrast.mean()
    adjustment = covariate_adjustment / n
    reuse_factor = reuse**2 + 2 * reuse - squared_weights
    variance = (np.sum((contrast - ate)**2) + reuse_factor @ local_variance) / n**2
    variance -= adjustment @ np.linalg.solve(information, adjustment)
    return np.array([ate]), np.array([[variance]]), (count, int(sizes.min()), int(sizes.max()))


def _weighting(method, y, treated, x, z, p, information, residual):
    """Eliminate the nuisance blocks of the stacked sandwich before forming its covariance.

    AIPW fits the outcome by OLS on z in each arm. Its arm block contributes the OLS score z(y - m) inside the arm,
    carried through the inverse Gram matrix. With z a constant this is the arm-mean form."""
    first_stage = np.linalg.solve(information, (residual[:, None] * x).T).T
    means, influence = [], []
    for arm, probability in ((False, 1 - p), (True, p)):
        members = treated == arm
        weights = members / probability
        if method == "ipw":
            denominator = weights.sum()
            mean = weights @ y / denominator
            weighted_residual = weights * (y - mean)
            score = weighted_residual
        else:
            inside = z[members]
            gram = inside.T @ inside
            fitted = z @ np.linalg.solve(gram, inside.T @ y[members])
            outcome_residual = y - fitted
            denominator = len(y)
            weighted_residual = weights * outcome_residual
            adjusted = weighted_residual + fitted
            mean = adjusted.mean()
            outcome_score = (members * outcome_residual)[:, None] * z
            outcome_derivative = (1 - weights) @ z
            score = adjusted - mean + outcome_score @ np.linalg.solve(gram, outcome_derivative)

        derivative = (weighted_residual * (p - int(arm))) @ x
        means.append(mean)
        influence.append((score + first_stage @ derivative) / denominator)

    estimates = np.array([means[1] - means[0], means[0]])
    effects = np.column_stack((influence[1] - influence[0], influence[0]))
    return estimates, effects.T @ effects, None


def _stats(estimates, covariance):
    variance = covariance.diagonal()
    if not np.isfinite(estimates).all() or not np.isfinite(covariance).all() or np.any(variance <= 0):
        raise Unsupported("teffects could not calculate positive finite variances")
    for b, se in zip(estimates, np.sqrt(variance)):
        z = b / se
        yield b, se, z, 2 * norm.sf(abs(z)), b - Z_975 * se, b + Z_975 * se


def _display(it, method, depvar, treatvar, n, stats, sizes):
    matching = sizes is not None
    estimator, outcome_model = METHODS[method]
    header = ["Treatment-effects estimation", f"Estimator      : {estimator}",
              f"Outcome model  : {outcome_model}", "Treatment model: logit"]
    if matching:
        requested, smallest, largest = sizes
        right = [f"Number of obs      = {n:>10,}", f"Matches: requested = {requested:>10}",
                 f"{'min':>18} = {smallest:>10}", f"{'max':>18} = {largest:>10}"]
        for left, value in zip(header, right):
            it.print(f"{left:<48}{value}")
    else:
        # The direct estimating equations do not produce an iteration trace.
        it.print(f"{header[0]:<49}Number of obs     = {n:>10,}")
        for line in header[1:]:
            it.print(line)

    width = 12 if matching else 16
    rule = "-" * (width + NUMW)
    divider = "-" * (width + 1) + "+" + "-" * (NUMW - 2)
    robust = " " * 14 + "AI robust" if matching else " " * 15 + "Robust"
    it.print(rule)
    it.print(f"{'':>{width}} |{robust}")
    shown = abbrev(depvar, width, names=memory_names(it))
    it.print(f"{shown:>{width}} | Coefficient  std. err.      z    P>|z|     [95% conf. interval]")
    it.print(divider)
    it.print(f"{'ATE':<{width}} |")
    it.print(f"{abbrev(treatvar, width, names=memory_names(it)):>{width}} |")
    it.print(coef_line("(1 vs 0)", True, *stats[0], namew=width))
    if not matching:
        it.print(divider)
        it.print(f"{'POmean':<{width}} |")
        it.print(f"{abbrev(treatvar, width, names=memory_names(it)):>{width}} |")
        it.print(coef_line("0", True, *stats[1], namew=width))
    it.print(rule)


@command("teffects", 8)
def cmd_teffects(it, rest):
    method, outcome, treatment, count, parsed = _syntax(rest)
    depvar, treatvar, y, treated, x, z = _sample(it.ds, row_mask(it, parsed), outcome, treatment)
    try:
        p, information, residual = _propensity(x, treated)
        if method == "aipw" and min(p.min(), 1 - p.max()) < PROPENSITY_FLOOR:
            raise Unsupported(f"teffects aipw with a propensity score below {PROPENSITY_FLOOR:g} is unsupported")
        if method == "psmatch":
            estimates, covariance, sizes = _matching(y, treated, x, p, information, count)
        else:
            estimates, covariance, sizes = _weighting(method, y, treated, x, z, p, information, residual)
    except np.linalg.LinAlgError as exc:
        raise Unsupported("teffects encountered a singular estimating system") from exc
    stats = list(_stats(estimates, covariance))
    _display(it, method, depvar, treatvar, len(y), stats, sizes)

    # Coefplot draws the ATE only. No open log prints the stored result names.
    plot = {"_b": estimates[:1], "V": covariance[:1, :1], "_colnames": [f"1.{treatvar}"]}
    it.e = {"cmd": "teffects", "_unpinned": _Unread(), "_teffects_plot": plot}
    it.r = {}
