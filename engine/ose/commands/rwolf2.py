"""Romano–Wolf step-down p-values for families of robust OLS models."""
from dataclasses import dataclass
import re

import numpy as np
from scipy.stats import t

from ..errors import StataError, Unsupported
from ..interp import command
from ..syntax import parse_options, parse_standard, scan, split_top, unquote
from ..table import abbrev
from .regress import cmd_regress, ols_robust


DEFAULT_SEED = 20261126


@dataclass
class Model:
    depvar: str
    term: str
    rows: np.ndarray
    y: np.ndarray
    X: np.ndarray
    column: int
    coefficient: float
    statistic: float
    df: int


def _parse(rest):
    body, options = split_top(rest)
    options = parse_options(options or "")
    for name, value in options.items():
        if name not in {"indepvars", "reps", "onesided"} or value is True:
            raise Unsupported(f"rwolf2 option {name}")
    terms = [part.strip() for part in options.get("indepvars", "").split(",")]
    reps = options.get("reps", "100").strip()
    if not re.fullmatch(r"[0-9]+", reps) or int(reps) < 1:
        raise Unsupported("rwolf2 requires a positive integer in reps()")
    side = unquote(options["onesided"]) if "onesided" in options else None
    if side not in (None, "positive", "negative"):
        raise Unsupported("rwolf2 onesided() requires positive or negative")

    models = []
    start = None
    for pos, char, depth, quoted in scan(body):
        if start is None:
            if char.isspace():
                continue
            if quoted or char != "(" or depth != 1:
                raise Unsupported("rwolf2 requires parenthesized regression models")
            start = pos + 1
        elif char == ")" and depth == 0 and not quoted:
            parts = body[start:pos].split(maxsplit=1)
            if len(parts) != 2 or len(parts[0]) < 3 or not "regress".startswith(parts[0]):
                raise Unsupported("rwolf2 supports only regress models")
            parsed = parse_standard(parts[1], using=False)
            vce = {name.lower(): value for name, value in parsed.options.items()}
            robust = vce.get("robust") is True or str(vce.get("vce", "")).strip() == "robust"
            if len(vce) != 1 or not robust:
                raise Unsupported("rwolf2 requires robust or vce(robust) in every model")
            if parsed.weight or parsed.exp is not None:
                raise Unsupported("rwolf2 supports only unweighted regressions")
            models.append(parts[1])
            start = None
    if start is not None or not models:
        raise Unsupported("rwolf2 requires complete parenthesized regression models")
    if len(terms) != len(models) or any(not re.fullmatch(r"[A-Za-z_]\w*", name) for name in terms):
        raise Unsupported("rwolf2 requires one variable name per model in indepvars()")
    return models, terms, int(reps), side


def _model(it, body, term):
    term = it.ds.find(term).name
    try:
        cmd_regress(it, body)
    except (np.linalg.LinAlgError, ZeroDivisionError):
        raise Unsupported("rwolf2 model has an undefined p-value") from None
    except StataError as exc:
        if exc.rc in (2000, 2001):
            raise Unsupported("rwolf2 model has an undefined p-value") from exc
        raise
    fit = it.e
    if term not in fit["_colnames"] or term == "_cons":
        raise Unsupported(f"rwolf2 variable {term} has no model p-value")
    column = fit["_colnames"].index(term)
    coefficient = fit["_b"][column]
    variance = fit["V"][column, column]
    if not np.isfinite(coefficient) or not np.isfinite(variance) or variance <= 0:
        raise Unsupported(f"rwolf2 variable {term} has an undefined model p-value")
    statistic = coefficient / np.sqrt(variance)
    if not np.isfinite(statistic):
        raise Unsupported(f"rwolf2 variable {term} has an undefined model p-value")
    rows = fit["_sample"]
    y = it.ds.var(fit["depvar"]).data[rows].astype(float)
    X = np.column_stack([col.data for col in fit["_cols"]] + [np.ones(len(y))])
    if len(fit["depvar"]) > 15:
        # The open log shows the depvar row only for names that fit the 15-column stub.
        raise Unsupported("rwolf2 dependent variable name longer than 15 characters (layout not seen in a log)")
    return Model(fit["depvar"], term, rows, y, X, column, coefficient, statistic, int(fit["df_r"]))


def _identified_columns(X, j, rep):
    """Columns of a rank-deficient resample that keep column j, in design order.

    A resample can lose a control (a rare dummy drawn as all zeros). When column j is not in the
    span of the others, its coefficient and HC1 variance do not depend on which basis of the other
    columns is kept, and the degrees of freedom use the rank. If column j is in their span the
    tested coefficient is not identified and the command stops."""
    rank = np.linalg.matrix_rank(X)
    if np.linalg.matrix_rank(np.delete(X, j, axis=1)) == rank:
        raise Unsupported(f"rwolf2 replication {rep}: the tested variable is collinear in the resample")
    keep = [j]
    for c in range(X.shape[1]):
        if c != j and np.linalg.matrix_rank(X[:, keep + [c]]) > len(keep):
            keep.append(c)
    keep.sort()
    return keep


def _fit_bootstrap(model, index, rep):
    X, y = model.X[index], model.y[index]
    j = model.column
    if np.linalg.matrix_rank(X) < X.shape[1]:
        keep = _identified_columns(X, j, rep)
        X, j = X[:, keep], keep.index(j)
    try:
        b, V, _ = ols_robust(y, X)
    except np.linalg.LinAlgError:
        raise Unsupported(f"rwolf2 replication {rep} has a singular fit") from None
    variance = V[j, j]
    if not np.isfinite(variance) or variance <= 0:
        raise Unsupported(f"rwolf2 replication {rep} has an undefined standard error")
    statistic = (b[j] - model.coefficient) / np.sqrt(variance)
    if not np.isfinite(statistic):
        raise Unsupported(f"rwolf2 replication {rep} has an undefined statistic")
    return statistic


def _bootstrap(models, reps, rng, write):
    # Filter a single stream of row draws through each estimation sample. Each
    # model gets n independent uniform pairs, and overlapping samples share draws.
    union = np.logical_or.reduce([model.rows for model in models])
    size = int(union.sum())
    maps = []
    for model in models:
        valid = model.rows[union]
        mapping = np.full(size, -1)
        mapping[valid] = np.arange(len(model.y))
        maps.append(mapping)

    statistics = np.empty((reps, len(models)))
    for rep, result in enumerate(statistics, 1):
        indices = [np.empty(len(model.y), dtype=np.intp) for model in models]
        filled = [0] * len(models)
        while any(count < len(index) for count, index in zip(filled, indices)):
            draws = rng.integers(size, size=size)
            for j, (mapping, index) in enumerate(zip(maps, indices)):
                if filled[j] < len(index):
                    selected = mapping[draws]
                    selected = selected[selected >= 0][:len(index) - filled[j]]
                    end = filled[j] + len(selected)
                    index[filled[j]:end] = selected
                    filled[j] = end
        for j, (model, index) in enumerate(zip(models, indices)):
            result[j] = _fit_bootstrap(model, index, rep)
        if rep % 50 == 0:
            write("." * 50 + f"     {rep}")
    if reps % 50:
        write("." * (reps % 50))
    return statistics


def _probabilities(models, bootstrap, side):
    observed = np.array([model.statistic for model in models])
    df = [model.df for model in models]
    if side == "positive":  # The option names the null; its rejection tail is negative.
        observed, bootstrap = -observed, -bootstrap
    if side is None:
        observed, bootstrap = np.abs(observed), np.abs(bootstrap)
    model_p = t.sf(observed, df)
    if side is None:
        model_p *= 2

    order = np.argsort(-observed, kind="stable")
    maxima = np.maximum.accumulate(bootstrap[:, order[::-1]], axis=1)[:, ::-1]
    denominator = len(bootstrap) + 1
    resample = (1 + np.count_nonzero(bootstrap >= observed, axis=0)) / denominator
    step_p = (1 + np.count_nonzero(maxima >= observed[order], axis=0)) / denominator
    adjusted = np.empty_like(step_p)
    adjusted[order] = np.maximum.accumulate(step_p)
    return np.column_stack((model_p, resample, adjusted))


def _print_table(it, models, probabilities, reps):
    it.print()
    it.print()
    it.print("Romano-Wolf step-down adjusted p-values")
    it.print(f"Number of resamples: {reps}")
    it.print()
    it.print()
    rule = "-" * 78
    it.print(rule)
    it.print(" " * 16 + "| Model p-value    Resample p-value    Romano-Wolf p-value")
    it.print("-" * 16 + "+" + "-" * 61)
    for model, (baseline, resample, adjusted) in zip(models, probabilities):
        it.print(f"{model.depvar:<15} |     ")
        it.print(f"{abbrev(model.term, 19):<15} |     {baseline:.4f}             "
                 f"{resample:.4f}              {adjusted:.4f}")
        it.print(rule)
    it.print()
    it.print()


@command("rwolf2")
def cmd_rwolf2(it, rest):
    models, terms, reps, side = _parse(rest)
    previous = it.e
    it.quiet += 1
    try:
        fits = []
        for model, term in zip(models, terms):
            it.e = previous
            fits.append(_model(it, model, term))
    finally:
        it.quiet -= 1
        it.e = previous
    # This engine's set seed currently records a value, without managing an RNG stream.
    seed = it.settings["seed"].partition(",")[0].strip()
    if seed and not re.fullmatch(r"[0-9]+", seed):
        raise Unsupported("rwolf2 requires a nonnegative integer set seed")
    # Without set seed the stream still starts from a fixed value, so a run is reproducible.
    rng = np.random.default_rng(int(seed) if seed else DEFAULT_SEED)
    it.print(f"Bootstrap replications ({reps}). This may take some time.")
    it.print("----+--- 1 ---+--- 2 ---+--- 3 ---+--- 4 ---+--- 5")
    probabilities = _probabilities(fits, _bootstrap(fits, reps, rng, it.print), side)
    _print_table(it, fits, probabilities, reps)
    it.e = {"cmd": "rwolf2", "RW": probabilities}
