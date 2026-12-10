"""Translate a vertical estimate and confidence-limit plot to twoway.

Behavior reference: Roger Newson, eclplot (SSC S431601, March 2021),
https://ideas.repec.org/c/boc/bocode/s431601.html
"""

from ..errors import StataError, Unsupported
from ..interp import command
from ..syntax import opt_lookup, parse_standard, unquote
from . import twoway


OPTIONS = "EPLOTtype() RPLOTtype() ESTOPTS() CIOPTS()"
ESTIMATE_TYPES = ("scatter", "connected", "line", "bar")
INTERVAL_TYPES = ("rarea", "rcap")


def _plot_type(options, name, kinds, default):
    value = unquote(options.get(name, "")).strip().lower()
    if not value:
        return default
    for kind in kinds:
        if len(value) >= 2 and kind.startswith(value) and kind in twoway.PLOT_TYPES:
            return kind
    raise Unsupported(f"eclplot {name}({value})")


def _layer(kind, columns, parsed, options):
    # Each layer keeps its own complete cases. An absent bound leaves the estimate visible.
    condition = f"!missing({', '.join(columns)})"
    if parsed.if_:
        condition += f" & ({parsed.if_})"
    limits = f" in {parsed.in_}" if parsed.in_ else ""
    styling = f", {options}" if options else ""
    return f"({kind} {' '.join(columns)} if {condition}{limits}{styling})"


@command("eclplot")
def cmd_eclplot(it, rest):
    parsed = parse_standard(rest, using=False)
    if parsed.weight:
        raise Unsupported("eclplot weights")
    if parsed.exp is not None or parsed.if_ == "" or parsed.in_ == "":
        raise StataError("invalid eclplot syntax", 198)
    names = it.ds.expand_varlist(parsed.varlist.split())
    if len(names) != 4:
        raise StataError("eclplot requires four variables", 102 if len(names) < 4 else 103)
    estimate, lower, upper, x = names

    own, overall = {}, ["legend(off)"]
    for option, value in parsed.options.items():
        try:
            key = next(iter(opt_lookup({option: value}, OPTIONS)))
        except StataError:
            overall.append(option if value is True else f"{option}({value})")
        else:
            if key.startswith("no") or value is True or key in own:
                raise Unsupported(f"eclplot {option}")
            own[key] = value

    eplot = _plot_type(own, "eplottype", ESTIMATE_TYPES, "scatter")
    rplot = _plot_type(own, "rplottype", INTERVAL_TYPES, "rcap")
    interval = _layer(rplot, (upper, lower, x), parsed, own.get("ciopts"))
    point = _layer(eplot, (estimate, x), parsed, own.get("estopts"))
    # The default puts caps over bars and below markers and lines. Range areas stay behind.
    layers = (point, interval) if (eplot, rplot) == ("bar", "rcap") else (interval, point)
    twoway.draw(it, f"{' '.join(layers)}, {' '.join(overall)}", check=_ordered_paths)


def _ordered_paths(graph):
    # Line, connected and rarea draw in data order. The witnessed data were already sorted by
    # the x variable, so whether eclplot sorts unsorted data is not settled: refuse that case.
    for plot in graph["plots"]:
        if plot["type"] in ("line", "connected"):
            xs = [x for segment_x, _ in plot["series"][0]["segs"] for x in segment_x.tolist()]
        elif plot["type"] == "rarea":
            xs = plot["x"].tolist()
        else:
            continue
        if any(b < a for a, b in zip(xs, xs[1:])):
            raise Unsupported(f"eclplot {plot['type']} with {plot['xname']} not in ascending order")
