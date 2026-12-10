"""Screen estout over titled single-equation logit and fixed-effects models."""
from math import isfinite, log

from ..errors import Unsupported
from ..interp import command
from ..syntax import parse_options, split_top, unquote
from ..table import abbrev
from .eststo import listed as eststo_names
from .esttab import (
    STAR_LEVELS, STARS, _coefficient_rows, _labels, _models, _screen_row,
    _stats_rows, _titles, _variable_labels,
)

LABEL_WIDTH = 20
VARIABLE_LABEL_LIMIT = 32
OPTIONS = {"cells", "label", "varlabels", "title", "stats", "starlevels"}


def _options(rest):
    head, options = split_top(rest)
    if head.strip():
        raise Unsupported("estout accepts only the models stored by eststo, on screen")
    opts = parse_options(options or "")
    for name in opts:
        if name not in OPTIONS:
            raise Unsupported(f"estout option {name}")
    for name in sorted(OPTIONS):
        if name not in opts:
            raise Unsupported(f"estout requires {name}")
        if name == "label":
            if opts[name] is not True:
                raise Unsupported("estout requires bare label")
        elif not isinstance(opts[name], str) or not opts[name].strip():
            raise Unsupported(f"estout {name}() requires an argument")
    cells = parse_options(opts["cells"])
    if (list(cells) != ["b", "se"] or not all(isinstance(arg, str) for arg in cells.values())
            or parse_options(cells["b"]) != {"star": True, "fmt": "%9.3f"}
            or parse_options(cells["se"]) != {"par": True, "fmt": "2"}):
        raise Unsupported("estout requires cells(b(star fmt(%9.3f)) se(par fmt(2)))")
    if " ".join(opts["starlevels"].split()) != STAR_LEVELS:
        raise Unsupported("estout starlevels() requires * 0.10 ** 0.05 *** 0.01")
    return opts


def _statistics(arg):
    names, suboptions = split_top(arg)
    keys = names.split()
    options = parse_options(suboptions or "")
    labels = options.get("label")
    if keys != ["N", "ll", "aic", "bic"] or options.keys() != {"label"} or not isinstance(labels, str):
        raise Unsupported("estout requires stats(N ll aic bic, label(...))")
    labels = _titles(labels, option="estout stats() label()")
    if len(labels) != len(keys) or not all(label.strip() and label.isprintable() for label in labels):
        raise Unsupported("estout stats() requires one label per statistic")
    return [(key, label, 3) for key, label in zip(keys, labels)]


def _with_information_criteria(est):
    n, ll, rank = (est.get(key, float("nan")) for key in ("N", "ll", "rank"))
    if not all(isfinite(value) for value in (n, ll, rank)) or n <= 0 or rank <= 0:
        raise Unsupported("estout model has no usable N, log likelihood or rank")
    return dict(est, aic=-2 * ll + 2 * rank, bic=-2 * ll + log(n) * rank)


@command("estout", 6)
def cmd_estout(it, rest):
    opts = _options(rest)
    statistics = _statistics(opts["stats"])
    caption = unquote(opts["title"])
    if not caption.strip() or not caption.isprintable():
        raise Unsupported("estout requires a printable, single-line title")
    overrides = _variable_labels(opts["varlabels"], command_name="estout")
    names = eststo_names(it)
    if not names:
        raise Unsupported("estout requires models stored by eststo")
    ests = _models(it, names, target="estout")
    titles = [est.get("_eststo_title", "") for est in ests]
    if not all(title.strip() and title.isprintable() for title in titles):
        raise Unsupported("estout requires a printable title on every stored model")
    depvar = ests[0]["depvar"]
    if any(est["depvar"] != depvar for est in ests):
        raise Unsupported("estout requires one dependent variable across stored models")
    if any(est["_fullnames"] != est["_colnames"] for est in ests):
        raise Unsupported("estout with omitted or base coefficients")
    equations = [est.get("_first_eq", "" if est["cmd"] == "xtreg" else est["depvar"]) for est in ests]
    equation_stub = depvar if all(name == depvar for name in equations) else "main"

    def align(cells, *, starred=False):
        stub, *values = cells
        if stub and not stub.isprintable():
            raise Unsupported("estout requires printable row labels")
        return _screen_row([abbrev(stub, LABEL_WIDTH), *values], LABEL_WIDTH,
                           command_name="estout", starred=starred)

    rule = "-" * (LABEL_WIDTH + 16 * len(ests))
    rows = ["", caption, rule, align(["", *titles]), align([""] + ["b/se"] * len(ests)), rule,
            align([equation_stub] + [""] * len(ests))]
    # Table A3 abbreviates a label longer than 32 characters from its first 32.
    labels = _labels(it, ests, max_length=VARIABLE_LABEL_LIMIT)
    coef_rows = list(_coefficient_rows(ests, labels, STARS, b_format=".3f", se_format=".2f",
                                       overrides=overrides, command_name="estout"))
    for index, cells in enumerate(coef_rows):
        if "(.)" in cells[1:]:
            raise Unsupported("estout with omitted or base coefficients")
        rows.append(align(cells, starred=index % 2 == 0))
    rows.append(rule)
    stat_models = [_with_information_criteria(est) for est in ests]
    rows.extend(align(cells) for cells in _stats_rows(stat_models, statistics, command_name="estout"))
    rows.append(rule)
    if max(map(len, rows)) >= it.linesize():
        raise Unsupported("estout screen table exceeds linesize")
    for row in rows:
        it.print(row)
