"""Predictive margins and average marginal effects."""

import re

import numpy as np
from scipy.special import expit
from scipy.stats import norm, t

from .. import fvars as FV
from ..errors import StataError, Unsupported
from ..interp import command
from ..syntax import opt_lookup, parse_standard
from ..table import NAMEW, NUMW, WIDE_MARGIN, _vlabels, abbrev, coef_line
from .listing import display_option_names
from .margins_predictions import (
    _at_legend, _design, _legend_lines, _model_columns, _predict, _profiles, _resolve, lag_grid, predictions,
)
from .mlogit import probabilities

DYDX_TOKEN = re.compile(r"(i\.)?([A-Za-z_][A-Za-z0-9_]*)")
# No open log prints dydx() for a factor with three or more levels (its `dy/dx wrt:` line is unwitnessed).
MAX_FACTOR_ROWS = 1
FACTOR_NOTE = "Note: dy/dx for factor levels is the discrete change from the base level."


def _effects_and_gradient(design, b, indices):
    """Return the average slopes and their Jacobian with respect to all logit coefficients."""
    eta = design @ b
    p = expit(eta)
    slope = p * expit(-eta)
    mean_slope = slope.mean()
    effects = b[indices] * mean_slope
    slope_gradient = (slope * (1 - 2 * p)) @ design / len(design)
    gradient = np.outer(b[indices], slope_gradient)
    gradient[np.arange(len(indices)), indices] += mean_slope
    return effects, gradient


def _fit_unchanged(it, e, label):
    """The estimation sample and design columns of the last fit, once checked against the data in memory."""
    sample = e.get("_sample")
    if (sample is None or e.get("_sample_ds") is not it.ds
            or e.get("_sample_epoch") != it.ds.row_epoch or len(sample) != it.ds.N):
        raise Unsupported(f"margins requires the original {label} estimation sample")
    cols = e["_cols"]
    # Margins predicts from the data in memory now, not from the copy the fit used. We hold only the
    # fit-time design, so any change to a regressor's values since the fit stops here.
    try:
        # A fit with repeated variables or cell terms (xtreg, fe) carries its own way to rebuild its columns.
        rebuild = e.get("_rebuild")
        current = rebuild() if rebuild else FV.design(it.ds, list(dict.fromkeys(col.term for col in cols)),
                                                      np.nonzero(sample)[0])
    except StataError as exc:
        raise Unsupported(f"margins after the {label} regressors changed ({exc.msg})") from exc
    if ([col.name for col in current] != [col.name for col in cols]
            or not all(np.array_equal(a.data, b.data) for a, b in zip(current, cols))):
        raise Unsupported(f"margins after the {label} regressors changed since the fit")
    return sample, cols


def _linear_dydx(it, e, options, dydx):
    """`margins, dydx(varlist) post` after `regress` or `xtreg, fe`: the coefficient and its variance, stored quietly.

    A linear prediction has the constant slope b_x, so the effect of an additive regressor and its covariance
    are the coefficient's own. Only the quiet form is built: the author logs that show this command print nothing
    (`qui margins`), so the printed table has no witness here."""
    if options.get("atmeans") is not None or "post" not in options:
        raise Unsupported("margins dydx() after a linear fit requires post and no other option")
    if not it.quiet:
        raise Unsupported("margins dydx() after a linear fit prints a table that no open log shows; "
                          "only the quiet form is built")
    if e.get("wtype"):
        raise Unsupported("margins dydx() after a weighted fit")
    if e.get("cmd") == "regress" and e.get("vce") not in ("ols", "robust", "cluster"):
        raise Unsupported("margins after regress with an unrecognized covariance")
    sample, cols = _fit_unchanged(it, e, e["cmd"])
    interacted = {comp.var for col in cols if col.term.interaction for comp in col.term.comps}
    additive = {col.name: j for j, col in enumerate(cols)
                if not col.term.interaction and not col.term.comps[0].factor
                and col.term.comps[0].time is None and not col.omitted}
    model_vars = list(dict.fromkeys(comp.var for col in cols for comp in col.term.comps))
    indices, names = [], []
    for token in dydx.split():
        match = DYDX_TOKEN.fullmatch(token)
        if match is None or match.group(1):
            raise Unsupported("margins dydx() after a linear fit requires plain variable names")
        # The name is looked up among the model's variables first: H0TT9U holds a variable that is the stem of a fitted
        # regressor and is in no model; naming the stem reports the fitted regressor (the esttab row is labelled so).
        word = match.group(2)
        if word in model_vars:
            name = word
        else:
            hits = [var for var in model_vars if var.startswith(word)]
            if len(hits) != 1 or not it.ds.varabbrev:
                raise Unsupported(f"margins dydx({token}) naming no single variable of the model")
            name = hits[0]
        if name in e.get("_unpinned", ()):
            raise Unsupported(f"margins dydx({name}): its coefficient is not pinned ({e['_unpinned'][name]})")
        if name in interacted or name not in additive:
            raise Unsupported(f"margins dydx({name}) requires an additive regressor kept in the fit")
        if name in names:
            raise Unsupported("margins dydx() with repeated variables")
        indices.append(additive[name])
        names.append(name)
    if any(len(label) > 32 for label in names):
        raise Unsupported("margins dydx() row label longer than 32 characters")
    effects = e["_b"][indices]
    covariance = e["V"][np.ix_(indices, indices)]
    if not np.isfinite(effects).all() or not np.isfinite(covariance).all():
        raise Unsupported("margins with nonfinite effects or covariance")
    it.r = {}
    fit_df = e.get("df_r")
    it.e = {"cmd": "margins", "N": float(sample.sum()), "_b": effects, "V": covariance, "_colnames": names,
            "_fit_df_r": float(fit_df) if fit_df is not None and np.isfinite(fit_df) and fit_df > 0 else None}


def _linear_factor_profiles(it, fit, options, dydx):
    """Discrete change in one binary factor across the levels of its interacting factor."""
    over = "over" in options
    mode = "over()" if over else "at()"
    if fit.get("wtype") or fit.get("vce") not in ("ols", "robust", "cluster"):
        raise Unsupported(f"margins dydx() {mode} requires an unweighted regress fit with supported covariance")
    match = DYDX_TOKEN.fullmatch(dydx.strip())
    if match is None:
        raise Unsupported(f"margins dydx() {mode} requires one binary factor")
    name = _resolve(it, match.group(2))
    values, n = _model_columns(it, fit)
    levels = {var: np.unique(data) for (var, factor), data in values.items() if factor}
    if name not in levels or len(levels[name]) != 2 or (name, False) in values:
        raise Unsupported(f"margins dydx() {mode} requires one binary factor")
    if over:
        group = options["over"]
        if not isinstance(group, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", group.strip()):
            raise Unsupported("margins over() requires one variable name")
        factor = _resolve(it, group.strip())
    else:
        averages, profiles = _profiles(it, options, {var for var, _ in values})
        if averages or len(profiles[0]) != 1:
            raise Unsupported("margins dydx() at() requires one fixed interacting factor")
        factor, = profiles[0]
    if factor == name or factor not in levels or (factor, False) in values:
        raise Unsupported(f"margins dydx() {mode} requires one {'grouping' if over else 'fixed'} interacting factor")

    cols = fit["_cols"]
    if over:
        if not any(not col.term.interaction and col.term.comps[0].key() == (factor, True) for col in cols):
            raise Unsupported("margins over() requires a fitted grouping factor main effect")
        if any(col.omitted for col in cols):
            raise Unsupported("margins over() requires a fit without omitted regressors")
        at = levels[factor]
        if _vlabels(it, factor) is not None or max(len(factor), len(str(int(at[-1]))) + 1) > NAMEW:
            raise Unsupported("margins over() group labels outside the witnessed numeric layout")
        profiles = [{factor: value} for value in at]
    else:
        at = np.array([profile[factor] for profile in profiles])
        if not np.isin(at, levels[factor]).all() or len(np.unique(at)) != len(at):
            raise Unsupported("margins dydx() at() requires distinct levels in the estimation sample")

    indices = [j for j, col in enumerate(cols) if name in col.term.vars]
    affected = [cols[j] for j in indices]
    main = [col for col in affected if not col.term.interaction]
    interactions = [col for col in affected if col.term.interaction]
    if (len(main) != 1 or main[0].term.comps[0].key() != (name, True) or not interactions
            or any(len(col.term.comps) != 2 or set(col.term.vars) != {name, factor}
                   or any(not comp.factor or comp.time is not None for comp in col.term.comps)
                   for col in interactions)):
        raise Unsupported(f"margins dydx() {mode} requires a binary main effect and one factor interaction")
    level, = main[0].levels
    base, = levels[name][levels[name] != level]
    if _vlabels(it, name) is not None:
        raise Unsupported(f"margins dydx({name}) of a value-labelled factor (layout not pinned)")
    base_label, effect_label = f"{int(base)}.{name}", f"{int(level)}.{name}"
    if max(len(base_label), len(effect_label)) > NAMEW:
        raise Unsupported(f"margins dydx() {mode} has a row label wider than the witnessed table")

    # Only columns involving the binary factor can change. Within each group, their contrast is constant.
    gradient = np.zeros((len(profiles), len(cols) + 1))
    for j, profile in enumerate(profiles):
        high = _design(affected, values, {}, profile | {name: level}, 1)
        low = _design(affected, values, {}, profile | {name: base}, 1)
        gradient[j, indices] = (high - low)[0, :-1]
    if any(cols[j].omitted and gradient[:, j].any() for j in indices):
        raise Unsupported(f"margins dydx() {mode} changes an omitted regressor")
    effects = gradient @ fit["_b"]
    covariance = gradient @ fit["V"] @ gradient.T
    variance = np.diag(covariance)
    df = fit.get("df_r")
    if (df is None or not np.isfinite(df) or df <= 0 or not np.isfinite(effects).all()
            or not np.isfinite(covariance).all() or np.any(variance <= 0)):
        raise Unsupported(f"margins dydx() {mode} has invalid delta-method covariance or degrees of freedom")
    se = np.sqrt(variance)
    statistic = effects / se
    critical = t.ppf(.975, df)
    stats = np.array([effects, se, statistic, 2 * t.sf(np.abs(statistic), df),
                      effects - critical * se, effects + critical * se])
    if not np.isfinite(stats).all():
        raise Unsupported(f"margins dydx() {mode} has nonfinite statistics")

    count = f"Number of obs = {n:,}"
    it.print("")
    it.print(f"{'Average marginal effects':<{NAMEW + NUMW - len(count)}}{count}")
    it.print(f"Model VCE: {fit.get('vcetype', 'OLS')}")
    it.print("")
    it.print("Expression: Linear prediction, predict()")
    it.print(f"dy/dx wrt:  {effect_label}")
    if over:
        it.print(f"Over:       {factor}")
    else:
        for line in _legend_lines(profiles, list(_at_legend(values, levels, {}, {factor}))):
            it.print(line)
    it.print("")
    rule = "-" * (NAMEW + NUMW)
    sep = "-" * (NAMEW + 1) + "+" + "-" * (NUMW - 2)
    left = " " * (NAMEW + 1) + "|"
    it.print(rule)
    it.print(left + "            Delta-method")
    it.print(left + "      dy/dx   std. err.      t    P>|t|     [95% conf. interval]")
    it.print(sep)
    it.print(f"{base_label:<{NAMEW}} |  (base outcome)")
    it.print(sep)
    it.print(f"{effect_label:<{NAMEW}} |")
    heading = factor if over else "_at"
    labels = [str(int(value)) for value in at] if over else map(str, range(1, len(at) + 1))
    it.print(f"{heading:>{NAMEW}} |")
    for label, row in zip(labels, stats.T):
        it.print(coef_line(label, True, *row))
    it.print(rule)
    it.print(FACTOR_NOTE)
    table = np.vstack([stats, np.full(len(at), df), np.full(len(at), critical), np.zeros(len(at))])
    metadata = "_margins_over" if over else "_margins_at"
    it.r = {"b": effects.reshape(1, -1), "V": covariance, "table": table, metadata: (factor, at)}


def _mlogit_dydx(it, e, options, dydx):
    """Effects at the means after mlogit for one continuous regressor or a two-level factor."""
    if "atmeans" not in options:
        raise Unsupported("margins dydx() after mlogit without atmeans (no log shows it)")
    fit = e["_mlogit"]
    _, cols = _fit_unchanged(it, e, "mlogit")
    outcomes = fit["outcomes"]
    if not np.array_equal(outcomes, np.arange(1, len(outcomes) + 1)):
        raise Unsupported("margins after mlogit with outcomes other than 1..K (the _predict numbering is not pinned)")
    tokens = dydx.split()
    match = DYDX_TOKEN.fullmatch(tokens[0]) if len(tokens) == 1 else None
    if match is None:
        raise Unsupported("margins dydx() after mlogit requires one variable")
    try:
        name = it.ds.find(match.group(2)).name
    except StataError as exc:
        raise Unsupported(f"margins dydx({tokens[0]}) ({exc.msg})") from exc
    mine = [(j, col) for j, col in enumerate(cols) if any(comp.var == name for comp in col.term.comps)]
    if len(mine) != 1:
        raise Unsupported(f"margins dydx({tokens[0]}) after mlogit requires an additive regressor entered once")
    index, col = mine[0]
    component = col.term.comps[0]
    if col.term.interaction or component.time is not None:
        raise Unsupported(f"margins dydx({tokens[0]}) after mlogit requires an additive regressor entered once")
    factor = component.factor
    if not factor and (match.group(1) or col.omitted):
        raise Unsupported(f"margins dydx({tokens[0]}) after mlogit requires a continuous regressor kept in the fit")
    if not factor and _vlabels(it, e["depvar"]) is not None:
        raise Unsupported("margins after mlogit with a value-labelled outcome")
    if factor and _vlabels(it, name) is not None:
        raise Unsupported(f"margins dydx({name}) of a value-labelled factor (layout not pinned)")
    values, n = _model_columns(it, e)
    levels = {var: np.unique(data) for (var, factor), data in values.items() if factor}
    if any(len(lv) < 2 for lv in levels.values()):
        raise Unsupported("margins atmeans after mlogit with a factor holding one level")
    if factor and len(levels[name]) != 2:
        raise Unsupported(f"margins dydx({name}) of a factor with more than two levels (no log shows its layout)")
    means = {}
    for key, data in values.items():
        var, is_factor = key
        if is_factor:
            means.update({(key, level): np.mean(data == level) for level in levels[var]})
        else:
            means[key, None] = data.mean()
    B = fit["B"]
    # The fitter returns probabilities base first, while its covariance packs non-base equations in B order.
    order = np.argsort([fit["base"], *fit["others"]])
    free = np.searchsorted(outcomes, fit["others"])
    indicators = outcomes[:, None] == np.asarray(fit["others"])

    def profile(fixed):
        x = _design(cols, values, means, fixed, 1)
        prob = probabilities(x, B)[0, order]
        # The logit Jacobian becomes the coefficient Jacobian after multiplying by the profile.
        logit_gradient = prob[:, None] * (indicators - prob[free])
        return prob, logit_gradient, logit_gradient[:, :, None] * x[0]

    if factor:
        level, = col.levels
        base, = (lv for lv in levels[name] if lv != level)
        prob_base, _, gradient_base = profile({name: base})
        prob_level, _, gradient_level = profile({name: level})
        effects = prob_level - prob_base
        gradient = gradient_level - gradient_base
    else:
        prob, logit_gradient, gradient = profile({})
        slopes = np.r_[0.0, B[index]][order]
        centered = slopes - prob @ slopes
        effects = prob * centered
        # Differentiate p_k (b_k - sum_j p_j b_j) at a fixed design profile.
        mean_slope_gradient = np.einsum("k,kjr->jr", slopes, gradient)
        gradient = centered[:, None, None] * gradient - prob[:, None, None] * mean_slope_gradient
        gradient[:, :, index] += logit_gradient
    gradient = gradient.reshape(len(outcomes), -1)
    covariance = gradient @ fit["V"] @ gradient.T
    variances = np.diag(covariance)
    if not np.isfinite(effects).all() or not np.isfinite(covariance).all() or np.any(variances <= 0):
        raise Unsupported("margins with nonfinite effects or invalid delta-method covariance")
    se = np.sqrt(variances)
    z = effects / se
    p = 2 * norm.sf(np.abs(z))
    halfwidth = norm.ppf(0.975) * se

    if factor:
        base_label, effect_label = f"{int(base)}.{name}", f"{int(level)}.{name}"
        width = max(len(base_label), len(effect_label)) + 1
        if width <= NAMEW or width > 33:
            raise Unsupported(f"margins after mlogit with a {width}-column name field (only 21 and 25 are in a log)")
    else:
        if len(name) > NAMEW:
            # Widen the column or abbreviate the name? No log shows a continuous row label past the name field.
            raise Unsupported(f"margins dydx({name}) after mlogit with a name longer than {NAMEW} characters")
        effect_label = name
        width = NAMEW
    if width + NUMW + (WIDE_MARGIN if width > NAMEW else 0) > it.linesize():
        raise Unsupported(f"margins dydx() table {width + NUMW} columns wide at linesize {it.linesize()}")
    depvar = e["depvar"]
    legend = list(_legend_lines([{}], list(_at_legend(values, levels, means, set()))))
    count = f"Number of obs = {n:,}"
    it.print("")
    it.print(f"{'Conditional marginal effects':<{NAMEW + NUMW - len(count)}}{count}")
    it.print(f"Model VCE: {e.get('vcetype', 'OIM')}")
    it.print("")
    it.print_wrapped(f"dy/dx wrt: {effect_label}")
    it.print("")
    for i, v in enumerate(outcomes, 1):
        it.print(f"{i}._predict: Pr({depvar}=={int(v)}), predict(pr outcome({int(v)}))")
    it.print("")
    for line in legend:
        it.print(line)
    it.print("")
    rule = "-" * (width + NUMW)
    sep = "-" * (width + 1) + "+" + "-" * (NUMW - 2)
    left = " " * (width + 1) + "|"
    it.print(rule)
    it.print(left + "            Delta-method")
    it.print(left + "      dy/dx   std. err.      z    P>|z|     [95% conf. interval]")
    it.print(sep)
    if factor:
        it.print(f"{base_label:<{width}} |  (base outcome)")
        it.print(sep)
    it.print(f"{effect_label:<{width}} |")
    it.print(f"{'_predict':>{width}} |")
    for i, row in enumerate(zip(effects, se, z, p, effects - halfwidth, effects + halfwidth), 1):
        it.print(coef_line(str(i), True, *row, namew=width))
    it.print(rule)
    if factor:
        it.print(FACTOR_NOTE)
    it.r = {}
    if "post" in options:
        # Generic readers require coefficient names, which this display does not establish.
        it.e = {"cmd": "margins", "N": n, "_mlogit_margins": {"b": effects, "V": covariance}}


@command("margins")
def cmd_margins(it, rest):
    try:
        parsed = parse_standard(rest, using=False)
        options = opt_lookup(parsed.options, "dydx() post at() atmeans saving() over()")
    except StataError as exc:
        raise Unsupported(f"margins syntax ({exc.msg})") from exc
    if len(display_option_names(parsed.opt_text)) != len(options):
        raise Unsupported("repeated margins options")
    if (parsed.if_ == "e(sample)" and not parsed.varlist
            and all(value is None for value in (parsed.in_, parsed.weight, parsed.exp))
            and options.keys() == {"at", "saving"}):
        return lag_grid(it, options)
    if any(value is not None for value in (parsed.if_, parsed.in_, parsed.weight, parsed.exp)):
        raise Unsupported("margins qualifiers, weights or expressions")
    if options.get("post", True) is not True:
        raise Unsupported("margins requires bare post when posting")
    if "dydx" not in options:
        return predictions(it, parsed.varlist, options)
    e = it.e
    factor_profiles = (not parsed.varlist and e.get("cmd") == "regress"
                       and options.keys() in ({"dydx", "at"}, {"dydx", "over"}))
    if not factor_profiles and (parsed.varlist or options.keys() - {"dydx", "post", "atmeans"}
                                or options.get("atmeans", True) is not True):
        raise Unsupported("margins dydx() with a marginlist or additional options")
    dydx = options.get("dydx")
    if not isinstance(dydx, str) or not dydx.split():
        raise Unsupported("margins requires dydx(varlist)")

    if factor_profiles:
        return _linear_factor_profiles(it, e, options, dydx)
    if e.get("cmd") == "mlogit":
        return _mlogit_dydx(it, e, options, dydx)
    if e.get("cmd") == "regress" or (e.get("cmd") == "xtreg" and e.get("model") == "fe"):
        return _linear_dydx(it, e, options, dydx)
    if e.get("cmd") != "logit" or e.get("vce", "oim") not in ("oim", "robust", "cluster"):
        raise Unsupported("margins requires logit with oim, robust or cluster covariance")
    if e.get("wtype"):
        raise Unsupported("margins dydx() after a weighted fit")
    sample, cols = _fit_unchanged(it, e, "logit")
    interacted = {comp.var for col in cols if col.term.interaction for comp in col.term.comps}
    additive = {col.name: j for j, col in enumerate(cols)
                if not col.term.interaction and not col.term.comps[0].factor
                and col.term.comps[0].time is None}
    # Main-effect factor columns by variable: {var: {level: column index}}.
    factor_cols = {}
    for j, col in enumerate(cols):
        comp = col.term.comps[0]
        if not col.term.interaction and comp.factor and comp.time is None:
            factor_cols.setdefault(comp.var, {})[col.levels[0]] = j
    atmeans = "atmeans" in options
    if not atmeans and any(col.status == "empty" for col in cols if not col.base):
        raise Unsupported("margins dydx() without atmeans after a logit perfect-prediction cut (no log shows it)")
    if atmeans and (interacted or any(comp.time is not None for col in cols for comp in col.term.comps)):
        raise Unsupported("margins atmeans with interactions or time-series operators in the model")

    requests = []   # (variable, factor?)
    for token in dydx.split():
        match = DYDX_TOKEN.fullmatch(token)
        if match is None:
            raise Unsupported("margins dydx() requires plain variable names")
        try:
            name = it.ds.find(match.group(2)).name
        except StataError as exc:
            raise Unsupported(f"margins dydx({token}) ({exc.msg})") from exc
        if name in interacted:
            raise Unsupported(f"margins dydx({name}) requires an additive regressor")
        if name in factor_cols and name not in additive:
            requests.append((name, True))
        elif name in additive and not match.group(1):
            requests.append((name, False))
        else:
            raise Unsupported(f"margins dydx({token}) requires an additive continuous or factor regressor")
    if len({name for name, _ in requests}) != len(requests):
        raise Unsupported("margins dydx() with repeated variables")
    if any(factor for _, factor in requests) and len(requests) > 1:
        raise Unsupported("margins dydx() naming a factor together with other variables")

    n = int(sample.sum())
    b = e["_b"]
    values, _ = _model_columns(it, e)
    levels = {name: np.unique(data) for (name, factor), data in values.items() if factor}
    means = {}
    empty = {}
    if atmeans:
        if any((name, True) in values and (name, False) in values for name, _ in values):
            raise Unsupported("margins atmeans with a variable entered both as a factor and as a continuous term")
        for key, data in values.items():
            name, factor = key
            if factor and len(levels[name]) == 1:
                # EX9SDT (log 10871675 l.1650-1689): after a logit whose perfect-prediction cut left `i.v` at level 0
                # with its other level shown as (empty), the At: list shows `v = 0` without (mean). The same log
                # (l.4045, 4137, 4222, 4307) shows `v = 0` and `v = 1` for a factor whose one sample level is an
                # (omitted) column after an `if v==#` filter. Other one-level forms (a nonzero (empty) level, a
                # fitted or interacted column) are in no log.
                fitted = [col for col in cols if not col.base and any(c.var == name for c in col.term.comps)]
                omitted = (len(fitted) == 1 and fitted[0].omitted and fitted[0].status == "omitted"
                           and fitted[0].levels[0] == levels[name][0])
                emptied = levels[name][0] == 0 and all(col.status == "empty" for col in fitted)
                if not fitted or any(col.term.interaction for col in fitted) or not (omitted or emptied):
                    raise Unsupported(f"margins atmeans with factor variable {name} holding one level in the sample "
                                      "(only the (empty) and (omitted) forms are in a log)")
                empty[name] = levels[name][0]
                means.update({(key, col.levels[0]): float(np.mean(data == col.levels[0])) for col in fitted})
            elif factor:
                means.update({(key, level): np.mean(data == level) for level in levels[name]})
            else:
                means[key, None] = data.mean()

    def profile_design(fixed):
        size = 1 if atmeans else n
        return _design(cols, values, means, fixed, size)

    effects, gradients, names = [], [], []
    for name, factor in requests:
        if not factor:
            j = additive[name]
            design = profile_design({})
            effect, gradient = _effects_and_gradient(design, b, [j])
            effects.append(effect[0])
            gradients.append(gradient[0])
            names.append(name)
            continue
        if _vlabels(it, name) is not None:
            # A labelled factor prints its levels under a heading in the coefficient table; no margins
            # log in the census window pins that form for dy/dx rows.
            raise Unsupported(f"margins dydx({name}) of a value-labelled factor (layout not pinned)")
        comp = next(col.term.comps[0] for col in cols if col.term.comps[0].var == name)
        base = levels[name][0] if comp.base is None else comp.base
        rows = factor_cols[name]
        if set(rows) != set(levels[name]) - {base}:
            raise Unsupported(f"margins dydx({name}) with a factor level absent from the fit")
        base_margin, base_gradient = _predict(profile_design({name: base}), b, False)
        for level in sorted(rows):
            margin, gradient = _predict(profile_design({name: level}), b, False)
            effects.append(margin - base_margin)
            gradients.append(gradient - base_gradient)
            names.append(f"{int(level)}.{name}")
    effects = np.array(effects)
    gradient = np.array(gradients)
    if any(factor for _, factor in requests) and len(names) > MAX_FACTOR_ROWS:
        raise Unsupported("margins dydx() of a factor with more than two levels (no log shows its layout)")
    labels = [label if "." in label else abbrev(label) for label in names]
    if len(set(labels)) != len(labels):
        raise Unsupported("margins dydx() labels with the same abbreviation")
    if max(map(len, labels)) > 32:
        raise Unsupported("margins dydx() row label longer than 32 characters")
    covariance = gradient @ e["V"] @ gradient.T
    variances = np.diag(covariance)
    if not np.isfinite(effects).all() or not np.isfinite(covariance).all() or np.any(variances <= 0):
        raise Unsupported("margins with nonfinite effects or invalid delta-method covariance")
    se = np.sqrt(variances)
    z = effects / se
    p = 2 * norm.sf(np.abs(z))
    halfwidth = norm.ppf(0.975) * se

    title = "Conditional marginal effects" if atmeans else "Average marginal effects"
    count = f"Number of obs = {n:,}"
    width = max(NAMEW, max(map(len, labels)))
    if width > NAMEW and width + NUMW + WIDE_MARGIN > it.linesize():
        # Witnessed widening (10871675) has the table 6+ columns inside the line; nearer the line the
        # coefficient table abbreviates or cuts instead, unpinned for margins.
        raise Unsupported(f"margins dydx() table {width + NUMW} columns wide at linesize {it.linesize()} "
                          "(widen-or-abbreviate rule not pinned this close to the line width)")
    it.print("")
    it.print(f"{title:<{NAMEW + NUMW - len(count)}}{count}")
    it.print(f"Model VCE: {e.get('vcetype', 'OIM')}")
    it.print("")
    it.print_wrapped(f"Expression: Pr({e['depvar']}), predict()")
    it.print_wrapped("dy/dx wrt:  " + " ".join(names))
    if atmeans:
        for line in _legend_lines([dict(empty)], list(_at_legend(values, levels, means, set(), empty))):
            it.print(line)
    it.print("")
    rule = "-" * (width + NUMW)
    left = " " * (width + 1) + "|"
    it.print(rule)
    it.print(left + "            Delta-method")
    it.print(left + "      dy/dx   std. err.      z    P>|z|     [95% conf. interval]")
    it.print("-" * (width + 1) + "+" + "-" * (NUMW - 2))
    for row in zip(labels, effects, se, z, p, effects - halfwidth, effects + halfwidth):
        label, *stats = row
        it.print(coef_line(label, False, *stats, namew=width))
    it.print(rule)
    if any(factor for _, factor in requests):
        it.print(FACTOR_NOTE)

    it.r = {}
    if "post" in options:
        it.e = {"cmd": "margins", "_b": effects, "V": covariance, "_colnames": names, "N": n}
