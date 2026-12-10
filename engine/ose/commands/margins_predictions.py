"""Counterfactual predictions and their joint delta-method covariance."""

from itertools import product
from math import prod
import re

import numpy as np
from scipy.special import expit
from scipy.stats import norm, t

from .. import missing as M
from ..dataset import Dataset, Variable, fits, to_float32
from ..dta import encode_dta
from ..errors import StataError, Unsupported
from ..fmt import gnum
from ..table import NAMEW, NUMW, _vlabels, abbrev, coef_line
from .control import numlist

NAME = r"[A-Za-z_][A-Za-z0-9_]*"
NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
AT_ITEM = re.compile(
    rf"(?:\((?P<means>means?)\)|(?P<name>{NAME})(?:\s*(?P<equal>==?)\s*"
    rf"(?:(?P<value>{NUMBER})|\((?P<values>(?:[^()]|\([^()]*\))*)\)))?)(?=\s|$)"
)
FACTOR_TERM = re.compile(rf"(?:i\.)?{NAME}(?:#(?:i\.)?{NAME})*")


def _model_columns(it, fit):
    sample = fit.get("_sample")
    if (sample is None or fit.get("_sample_ds") is not it.ds
            or fit.get("_sample_epoch") != it.ds.row_epoch or len(sample) != it.ds.N):
        raise Unsupported("margins requires the original estimation sample")
    rows = np.flatnonzero(sample)
    components = {comp.key(): comp for col in fit["_cols"] for comp in col.term.comps}
    try:
        values = {key: comp.data(it.ds, rows) for key, comp in components.items()}
    except StataError as exc:
        raise Unsupported(f"margins after the model regressors changed ({exc.msg})") from exc
    if any(data.dtype.kind not in "fiu" or not np.all(np.abs(data) <= M.MAXDOUBLE) for data in values.values()):
        raise Unsupported("margins with missing or nonnumeric model regressors")
    original = _design(fit["_cols"], values, {}, {}, len(rows))
    if any(not np.array_equal(original[:, j], col.data) for j, col in enumerate(fit["_cols"])):
        raise Unsupported("margins after the model regressors changed since the fit")
    return values, len(rows)


def _number_list(text):
    # Bound the expansions before calling the shared numlist parser. A large
    # step range can otherwise overflow or stop advancing in floating point.
    tokens = text.replace(",", " ").split()
    for token in tokens:
        if re.fullmatch(NUMBER, token):
            continue
        span = re.fullmatch(r"(-?[\d.]+)(?:\((-?[\d.]+)\)|/)(-?[\d.]+)", token)
        if span is None:
            raise Unsupported("margins requires a numeric list in at()")
        try:
            start, step, end = (float(value) if value is not None else 1.0 for value in span.groups())
        except ValueError as exc:
            raise Unsupported("margins requires a numeric list in at()") from exc
        if (not step or start + step == start or end + step == end
                or not abs((end - start) / step) < 10_000):
            raise Unsupported("margins at() numeric range is invalid or too large")
    values = numlist(text)
    if not values or len(values) > 10_000 or not np.all(np.abs(values) <= M.MAXDOUBLE):
        raise Unsupported("margins at() requires a nonempty list of finite values")
    return values


def _resolve(it, token):
    try:
        return it.ds.find(token).name
    except StataError as exc:
        raise Unsupported(f"margins variable {token} ({exc.msg})") from exc


def _profiles(it, options, model_vars, *, factor_order=()):
    averages = set(model_vars) if "atmeans" in options else set()
    fixed = {}
    if "at" not in options:
        return averages, [{}]
    arg = options["at"]
    if not isinstance(arg, str) or not arg.strip():
        raise Unsupported("margins requires an argument in at()")

    expecting_mean = False
    in_means = False
    rest = arg.strip()
    while rest:
        item = AT_ITEM.match(rest)
        if item is None:
            raise Unsupported(f"margins at() syntax near {rest.split()[0]}")
        rest = rest[item.end():].lstrip()
        marker, token, equal, value, values = item.groups()
        if expecting_mean and (marker or equal):
            raise Unsupported("margins at() mean requires a variable list")
        if marker:
            in_means = expecting_mean = True
            continue
        if in_means and equal is None and token == "_all":
            averages.update(model_vars)
            expecting_mean = False
            continue
        name = _resolve(it, token)
        if name not in model_vars:
            raise Unsupported(f"margins at() variable {name} is not in the model")
        if equal is None and in_means:
            averages.add(name)
            expecting_mean = False
            continue
        if equal is None or (equal == "==" and values is None) or name in fixed:
            raise Unsupported(f"margins at() requires one assignment for {name}")
        in_means = False
        fixed[name] = _number_list(values if values is not None else value)
    if expecting_mean:
        raise Unsupported("margins at() mean requires a variable list")
    if prod(map(len, fixed.values())) > 10_000:
        raise Unsupported("margins at() has too many profiles")
    enumeration = tuple(fixed)
    if len(fixed) == 2 and fixed.keys() <= set(factor_order):
        # Number the witnessed two-factor grids in profile legend order.
        enumeration = tuple(name for name in factor_order if name in fixed)
    # Retain the at() argument order within each row for default plot dimensions.
    positions = {name: index for index, name in enumerate(enumeration)}
    return averages, [{name: combo[positions[name]] for name in fixed}
                      for combo in product(*(fixed[name] for name in enumeration))]


def _margin_terms(it, varlist, levels):
    terms = []
    for token in varlist.split():
        if not FACTOR_TERM.fullmatch(token):
            raise Unsupported("margins requires factor terms in the marginlist")
        term = tuple(_resolve(it, part.removeprefix("i.")) for part in token.split("#"))
        if len(set(term)) != len(term) or term in terms or any(name not in levels for name in term):
            raise Unsupported("margins requires distinct factor terms in the model")
        terms.append(term)
    return terms or [()]


def _design(columns, values, means, fixed, n):
    """Evaluate the fitted columns at this profile, using their fit-time levels."""
    design = np.ones((n, len(columns) + 1))
    for j, col in enumerate(columns):
        for comp, level in zip(col.term.comps, col.levels):
            key = comp.key()
            if comp.name in fixed:
                value = fixed[comp.name]
                component = value == level if comp.factor else value
            elif (key, level) in means:
                component = means[key, level]
            else:
                value = values[key]
                component = value == level if comp.factor else value
            design[:, j] *= component
    return design


def _at_legend(values, levels, means, fixed_names, empty=()):
    """Legend entries follow the order of the regressors in the model.

    A factor in `empty` holds one level in the sample, its fitted columns shown as (empty): it is listed once by its
    bare name at that value, without `(mean)` (EX9SDT log 10871675 l.1676), and its value comes from the profile."""
    seen_fixed = set()
    for key in values:
        name, factor = key
        if factor and name in empty:
            yield name, name, None
            continue
        if name in fixed_names:
            if name not in seen_fixed:
                yield name, name, None
                seen_fixed.add(name)
            continue
        for level in levels[name] if factor else (None,):
            if (key, level) in means:
                label = f"{int(level)}.{name}" if factor else name
                yield label, None, means[key, level]


def _legend_lines(profiles, legend):
    if not legend:
        return
    multi = len(profiles) > 1
    tags = [f"{i}._at:" for i in range(1, len(profiles) + 1)] if multi else ["At:"]
    tag_width = len(tags[-1]) + 1
    names = [abbrev(name, 16) if multi else name for name, _, _ in legend]
    name_width = max(map(len, names))
    rows = [[gnum(mean if variable is None else fixed[variable]) for _, variable, mean in legend]
            for fixed in profiles]
    value_width = max(len(value) for row in rows for value in row)
    for tag, row in zip(tags, rows):
        for name, value, (_, variable, _) in zip(names, row, legend):
            suffix = " (mean)" if variable is None else ""
            yield f"{tag:<{tag_width}}{name:<{name_width}} = {value:>{value_width}}{suffix}"
            tag = ""


def _predict(design, b, linear):
    eta = design @ b
    if linear:
        return eta.mean(), design.mean(axis=0)
    p = expit(eta)
    return p.mean(), (p * expit(-eta)) @ design / len(design)


def _output(it, fit, n, adjusted, profiles, legend, headings, labels, stats):
    linear = fit["cmd"] == "regress"
    title = "Adjusted predictions" if adjusted else "Predictive margins"
    count = f"Number of obs = {n:,}"
    expression = "Linear prediction" if linear else f"Pr({fit['depvar']})"
    stat = "t" if linear else "z"
    vce = fit.get("vcetype", "OLS" if linear else "OIM")

    width = max(NAMEW, max(map(len, headings.values()), default=0))
    rule = "-" * (width + NUMW)
    left = " " * (width + 1) + "|"
    it.print("")
    it.print(f"{title:<{NAMEW + NUMW - len(count)}}{count}")
    it.print(f"Model VCE: {vce}")
    it.print("")
    it.print_wrapped(f"Expression: {expression}, predict()")
    for line in _legend_lines(profiles, legend):
        it.print(line)
    it.print("")
    it.print(rule)
    it.print(left + "            Delta-method")
    it.print(left + f"     Margin   std. err.      {stat}    P>|{stat}|     [95% conf. interval]")
    it.print("-" * (width + 1) + "+" + "-" * (NUMW - 2))
    for index, (label, row) in enumerate(zip(labels, stats)):
        if index in headings:
            if index:
                it.print(left)
            it.print(f"{headings[index]:>{width}} |")
        it.print(coef_line(label, label != "_cons", *row, namew=width))
    it.print(rule)


def predictions(it, varlist, options):
    saving = "saving" in options
    fit = it.e
    linear = fit.get("cmd") == "regress"
    if saving:
        if options.keys() != {"at", "saving"} or varlist or not linear or fit.get("vce") != "cluster":
            raise Unsupported("margins saving() requires at() after clustered regress")
    elif options.keys() - {"at", "atmeans", "post"} or options.get("atmeans", True) is not True:
        raise Unsupported("margins prediction options")
    if not linear and fit.get("cmd") != "logit":
        raise Unsupported("margins predictions require regress or logit")
    if fit.get("_noconstant"):
        raise Unsupported("margins predictions after regress, noconstant (no log shows them)")
    if fit.get("wtype"):
        raise Unsupported("margins predictions after a weighted fit")
    values, n = _model_columns(it, fit)
    levels = {name: np.unique(data) for (name, factor), data in values.items() if factor}
    model_vars = {name for name, _ in values}
    factor_order = tuple(levels) if linear and not varlist else ()
    averages, profiles = _profiles(it, options, model_vars, factor_order=factor_order)
    terms = _margin_terms(it, varlist, levels)
    # Row labels print numeric levels; a value-labelled factor prints its labels instead.
    labelled = [name for term in terms for name in term if _vlabels(it, name)]
    if labelled:
        raise Unsupported(f"margins rows for value-labelled factor {labelled[0]}")
    multi = len(profiles) > 1
    if multi and any(len(term) > 1 for term in terms):
        raise Unsupported("margins layout for multiple at() profiles of a factor interaction")
    fixed_names = profiles[0].keys()
    if fixed_names & {name for term in terms for name in term}:
        raise Unsupported("margins at() fixes a variable in the marginlist")
    if any(value not in levels[name] for profile in profiles
           for name, value in profile.items() if name in levels):
        raise Unsupported("margins at() sets a factor to a level outside the estimation sample")

    means = {}
    for key, data in values.items():
        name, factor = key
        if name in averages:
            if factor:
                means.update({(key, level): np.mean(data == level) for level in levels[name]})
            else:
                means[key, None] = data.mean()
    legend = list(_at_legend(values, levels, means, fixed_names))
    if saving:
        if averages or len(fixed_names) != 2 or not fixed_names <= levels.keys():
            raise Unsupported("margins saving() requires two fixed factors")
        # Saved _atN names follow the printed factor assignments. Plot
        # dimensions below still follow at() argument order.
        at_columns = [np.array([profile[name] for profile in profiles])
                      for _, name, _ in legend]
        if (any(len(np.unique(column)) < 2 or not fits(column, "byte") for column in at_columns)
                or len(set(zip(*at_columns))) != len(profiles)):
            raise Unsupported("margins saving() requires distinct byte-valued factor levels")

    margins, gradients, labels, names = [], [], [], []
    headings = {}
    total = len(profiles) * sum(prod(len(levels[name]) for name in term) for term in terms)
    if total > 10_000:
        raise Unsupported("margins has too many predictions to form a covariance matrix")
    for term in terms:
        heading = "#".join(("_at", *term) if multi else term)
        if heading:
            headings[len(names)] = heading
        combos = list(product(*(levels[name] for name in term)))
        for index, profile in enumerate(profiles, 1):
            for combo in combos:
                fixed = profile | dict(zip(term, combo))
                size = 1 if all(name in averages or name in fixed for name, _ in values) else n
                design = _design(fit["_cols"], values, means, fixed, size)
                estimate, gradient = _predict(design, fit["_b"], linear)
                margins.append(estimate)
                gradients.append(gradient)
                level_text = [str(int(level)) for level in combo]
                keys = [f"{level}.{name}" for name, level in zip(term, level_text)]
                if multi:
                    level_text.insert(0, str(index))
                    keys.insert(0, f"{index}._at")
                labels.append(" ".join(level_text) or "_cons")
                names.append("#".join(keys) or "_cons")

    margins = np.array(margins)
    gradient = np.array(gradients)
    covariance = gradient @ fit["V"] @ gradient.T
    variance = np.diag(covariance)
    if not np.isfinite(margins).all() or not np.isfinite(covariance).all() or np.any(variance <= 0):
        raise Unsupported("margins with nonfinite predictions or invalid delta-method covariance")
    se = np.sqrt(variance)
    statistic = margins / se
    distribution = t(fit["df_r"]) if linear else norm
    critical = distribution.ppf(.975)
    stats = np.array([margins, se, statistic, 2 * distribution.sf(np.abs(statistic)),
                      margins - critical * se, margins + critical * se])
    if not np.isfinite(stats).all():
        raise Unsupported("margins with nonfinite prediction statistics")
    if saving:
        from .marginsplot import _save

        saved_values = stats[[0, 4, 5]]
        if np.any(np.abs(saved_values) > M.MAXDOUBLE):
            raise Unsupported("margins saving() with predictions outside the DTA numeric range")
        columns = [Variable(name, "byte", np.ones(len(names)), vlabel=name) for name in ("_term", "_atopt")]
        columns.extend(Variable(f"_at{index}", "byte", column)
                       for index, column in enumerate(at_columns, 1))
        columns.extend(Variable(name, "double", column)
                       for name, column in zip(("_margin", "_ci_lb", "_ci_ub"), saved_values))
        columns.insert(-2, _saved_pvalue(stats[3]))
        # QQGCLX appends of these files print one note per label, _term before _atopt. No
        # published log shows the label text: it repeats our own term name and the at() request.
        saved_labels = {"_term": {1: "#".join(terms[0]) or "_cons"},
                  "_atopt": {1: "at(" + " ".join(options["at"].split()) + ")"}}
        payload, _ = encode_dta(Dataset(columns, label="Created by command margins; also see char list",
                                        value_labels=saved_labels))
        _save(it, options["saving"], ".dta", payload, require_replace=True)
    table = np.vstack([stats, np.full(len(names), fit["df_r"] if linear else M.SYSMISS),
                       np.full(len(names), critical), np.zeros(len(names))])

    # Marginlist factors are fixed at each level too (census 11582836.log l.2396-2398).
    adjusted = model_vars <= averages | fixed_names | {name for term in terms for name in term}
    _output(it, fit, n, adjusted, profiles, legend, headings, labels, stats.T)
    # saving() prints nothing (QQGCLX: 8 silent saves; census 12-04: no `file ... saved` after a margins table).
    it.r = {"b": margins.reshape(1, -1), "V": covariance, "table": table}
    if not varlist and len(fixed_names) == 1 and fixed_names.isdisjoint(levels):
        name, = fixed_names
        it.r["_margins_at"] = (name, np.array([profile[name] for profile in profiles]))
    if len(fixed_names) == 2 and fixed_names <= set(factor_order):
        # Default plot dimensions follow at() argument order. Columns follow
        # the same profile order as b and table, irrespective of display order.
        it.r["_margins_factor_grid"] = tuple(
            (name, np.array([profile[name] for profile in profiles])) for name in fixed_names
        )
    if "post" in options:
        it.e = {"cmd": "margins", "_b": margins.copy(), "V": covariance.copy(), "_colnames": names}
        if linear:
            it.e["df_r"] = fit["df_r"]
            if multi and not varlist:
                it.e.update(N=n, _sample=fit["_sample"], _sample_ds=fit["_sample_ds"],
                            _sample_epoch=fit["_sample_epoch"])


def _saved_pvalue(pvalues):
    """The saved p-values at float precision, in the smallest type that holds them exactly.

    QQGCLX's Figure 5 files: every p of topics 1 and 2 rounds to 0 at float precision and
    appending topic 3, the first with a nonzero float p, widens `_pvalue` from byte to float.
    """
    tiny = (pvalues > 0) & (pvalues < np.finfo(np.float32).tiny)
    if np.any(tiny & (pvalues.astype(np.float32) != 0)):
        # Below float's normal range, whether a value keeps a subnormal float is unwitnessed.
        raise Unsupported("margins saving() with a p-value below float precision's normal range")
    values = to_float32(pvalues)
    kind = next(kind for kind in ("byte", "int", "long", "float") if fits(values, kind))
    return Variable("_pvalue", kind, values)


def lag_grid(it, options):
    """Predict over a single lag grid on the stored PPML or OLS sample."""
    fit = it.e
    cmd = fit.get("cmd")
    linear = cmd == "regress"
    if cmd not in {"regress", "ppmlhdfe"} or fit.get("wtype") or fit.get("_noconstant"):
        raise Unsupported("the margins lag grid requires unweighted regress or ppmlhdfe")
    match = re.fullmatch(rf"[Ll]\.({NAME})\s*=\s*\((.+)\)", str(options["at"]))
    if match is None:
        raise Unsupported("margins requires at(L.variable=(numlist))")
    name = "L." + _resolve(it, match[1])
    values, n = _model_columns(it, fit)
    if (name, False) not in values or (name, True) in values:
        raise Unsupported("margins lag grid requires a continuous fitted lag")
    at = np.asarray(_number_list(match[2]))
    if len(at) < 2 or len(at) > 1000:
        raise Unsupported("margins lag grid requires 2 to 1000 values")

    d = None
    if not linear:
        d_name = fit["d"]
        if not d_name or not it.ds.has(d_name):
            raise Unsupported("margins after ppmlhdfe requires the stored d() variable")
        var = it.ds.var(d_name)
        if var.isstr:
            raise Unsupported("margins requires a numeric d() variable")
        d = var.data[fit["_sample"]]
        if not np.all(np.abs(d) <= M.MAXDOUBLE):
            raise Unsupported("margins with missing or nonfinite absorbed effects")

    b = fit["_b"]
    estimates, gradients = [], []
    with np.errstate(over="ignore", invalid="ignore"):
        for value in at:
            design = _design(fit["_cols"], values, {}, {name: value}, n)
            eta = design @ b
            if linear:
                estimates.append(eta.mean())
                gradients.append(design.mean(axis=0))
            else:
                mu = np.exp(eta + d)
                estimates.append(mu.mean())
                gradients.append(mu @ design / n)
    estimate, gradient = np.asarray(estimates), np.asarray(gradients)
    covariance = gradient @ fit["V"] @ gradient.T
    variance = np.diag(covariance)
    if not np.isfinite(covariance).all() or np.any(variance <= 0):
        raise Unsupported("margins with invalid delta-method covariance")
    se = np.sqrt(variance)
    statistic = estimate / se
    distribution = t(fit["df_r"]) if linear else norm
    critical = distribution.ppf(.975)
    stats = np.array([estimate, se, statistic, 2 * distribution.sf(np.abs(statistic)),
                      estimate - critical * se, estimate + critical * se])
    if not np.isfinite(stats).all():
        raise Unsupported("margins with nonfinite prediction statistics")

    from .marginsplot import save_grid

    filename, missing = save_grid(it, options["saving"], name, at, stats)
    _lag_grid_output(it, fit, n, name, at, stats.T, linear)
    if missing:
        it.print(f"(note: file {filename} not found)")
    it.r = {"b": estimate.reshape(1, -1), "V": covariance,
            "table": np.vstack([stats, np.full(len(at), fit["df_r"] if linear else M.SYSMISS),
                                np.full(len(at), critical), np.zeros(len(at))]),
            "_lag_grid": (name, at, stats)}


def _lag_grid_output(it, fit, n, name, at, stats, linear):
    stat = "t" if linear else "z"
    expression = "Linear prediction" if linear else f"Predicted mean of {fit['depvar']}"
    it.print("")
    it.print(f"{'Predictive margins':49}Number of obs     = {n:>10,}")
    it.print(f"Model VCE    : {fit.get('vcetype', 'OLS')}")
    it.print("")
    it.print_wrapped(f"Expression   : {expression}, predict()")
    for index, value in enumerate(at, 1):
        it.print("")
        it.print(f"{f'{index}._at':13}: {abbrev(name):15} = {gnum(value):>11}")
    it.print("")
    rule = "-" * (NAMEW + NUMW)
    it.print(rule)
    it.print("             |            Delta-method")
    it.print(f"             |     Margin   Std. Err.      {stat}    P>|{stat}|     [95% Conf. Interval]")
    it.print("-------------+" + "-" * (NUMW - 2))
    it.print("         _at |")
    for index, row in enumerate(stats, 1):
        it.print(coef_line(str(index), True, *row))
    it.print(rule)
