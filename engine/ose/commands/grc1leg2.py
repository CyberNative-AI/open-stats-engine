"""Combine saved categorical panels with one shared legend."""
import math
import re
from copy import deepcopy

from ..errors import StataError, Unsupported
from ..interp import command
from ..syntax import parse_options, split_top, unquote
from . import graph


OPTIONS = {"r": "rows", "rows": "rows", "legend": "legend", "legendfrom": "legend",
           "position": "position", "labsize": "labsize", "scheme": "scheme",
           "xsize": "xsize", "ysize": "ysize"}
POINTS_PER_INCH = 72


def _parse_options(text):
    opts = {}
    for key, value in parse_options(text).items():
        name = OPTIONS.get(key.lower())
        if name is None or name in opts or not isinstance(value, str):
            raise Unsupported(f"grc1leg2 option {key}")
        opts[name] = value.strip()
    return opts


def _rows(value):
    if value is None:
        return None
    digits = value.lstrip("0")
    if not re.fullmatch(r"[1-9][0-9]{0,2}", digits) or int(digits) >= graph.GPH_PANEL_LIMIT:
        raise StataError("invalid rows()", 198)
    return int(digits)


def _size(value, default, option):
    if value is None:
        return default
    try:
        points = float(value) * POINTS_PER_INCH
    except ValueError:
        raise StataError(f"invalid {option}()", 198) from None
    if not math.isfinite(points) or not 1 <= points <= graph.MAX_COMBINED_CANVAS_PT:
        raise StataError(f"invalid {option}()", 198)
    return round(points)


@command("grc1leg2")
def cmd_grc1leg2(it, rest):
    names, option_text = split_top(rest)
    if "*" in names or "?" in names:
        raise StataError("wildcards are not allowed in the graph name list", 198)
    tokens = list(graph._combine_names(names))
    if not tokens:
        raise StataError("invalid syntax", 198)
    filenames = []
    for token in tokens:
        name = unquote(token)
        if token == name:
            raise Unsupported("grc1leg2 requires quoted saved graph names")
        filenames.append(graph._saved_basename(name, "grc1leg2"))
    keys = [name.casefold() for name in filenames]
    if len(set(keys)) != len(keys):
        raise StataError("duplicate names in graph name list", 198)

    opts = _parse_options(option_text or "")
    source = 0
    if "legend" in opts:
        name = unquote(opts["legend"])
        key = name.casefold()
        if not key.endswith(".gph"):
            key += ".gph"
        if key not in keys:
            raise StataError(f"-{name}- not found in graph name list", 198)
        source = keys.index(key)
    if opts.get("position", "6") != "6":
        raise Unsupported("grc1leg2 position() other than 6")
    labsize = opts.get("labsize")
    if labsize is not None and labsize.lower() != "vsmall":
        raise Unsupported("grc1leg2 labsize() other than vsmall")
    scheme = opts.get("scheme", "plotplain").lower()
    if scheme not in ("plotplain", "plotplainblind"):
        raise Unsupported("grc1leg2 scheme() other than plotplain or plotplainblind")
    rows, cols = graph._combine_grid(len(filenames), rows=_rows(opts.get("rows")))
    width = _size(opts.get("xsize"), graph.W_PT, "xsize")
    height = _size(opts.get("ysize"), graph.H_PT, "ysize")
    kids, bounded = graph._combine_children(it, [(name, "local") for name in filenames], current_session=True)
    if any(kid["kind"] != "catplot" for kid in kids):
        raise Unsupported("grc1leg2 requires saved catplot panel state")
    # read_state has checked that the source has nonempty keys and labels.
    legend = kids[source]["legend"]
    combined = {"kind": "combine", "children": kids, "rows": rows, "cols": cols, "colfirst": False,
                "title": "", "no_inner_margin": True, "bounded": bounded, "canvas": (width, height),
                "scheme": scheme, "legend": deepcopy(legend), "legend_labsize": labsize and labsize.lower()}
    graph._publish_combine(it, combined)
    it.print("-grc1leg2- working...")
