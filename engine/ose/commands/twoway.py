"""Shared renderer for scatter, line, connected, bar, rcap, rspike and rarea.

What must be right are the plotted values: which observations become points, bars, caps and areas, and in what
order. The figure's look is ours. Documented look options may affect rendering; other known look options
are ignored. Data options are honoured or refused with Unsupported. An unlisted option is refused too.
"""
import math
import re
from itertools import repeat
from decimal import Decimal

import numpy as np

from .. import missing as M
from ..errors import StataError, Unsupported
from ..fmt import fmt_num, gnum
from ..interp import command
from ..syntax import _match, opt_lookup, parse_options, parse_standard, scan, split_top, unquote
from .data import row_mask

# plot type -> shortest accepted abbreviation
PLOT_TYPES = {"scatter": 2, "line": 2, "connected": 3, "bar": 2, "rcap": 4, "rspike": 3, "rarea": 5}

PLOT_LOOK = ("COLor() FColor() FIntensity() LColor() LWidth() LPattern() LStyle() LAlign() MColor() MFColor() "
             "MLColor() MLWidth() MSymbol() MSize() MStyle() MSAngle() CLColor() CLWidth() CLPattern() CLStyle() "
             "PStyle() BColor() BLColor() BLWidth() BStyle() PCYcle() MLABColor() MLABSize() MLABPosition() "
             "MLABAngle() MLABGap() MLABStyle()")
# Data options: honoured (sort, cmissing, base, barwidth, yaxis(1), xaxis(1), vertical) or refused.
PLOT_DATA = ("SORT CMissing() BASE() BARWidth() YAXis() XAXis() HORizontal VERTical RECast() CONnect() BY() "
             "MLAbel()")
MARKER_LOOK = {"msymbol", "mlabcolor", "mlabsize", "mlabposition", "mlabangle", "mlabgap", "mlabstyle"}
OVERALL_LOOK = ("TItle() SUBtitle() XTItle() YTItle() XLAbel() YLAbel() XTICk() YTICk() XMTick() YMTick() "
                "XMLabel() YMLabel() XLIne() YLIne() SCHeme() GRAPHRegion() PLOTRegion() LEGend() NOTE() "
                "CAPtion() NAME() SAVing() XSIZe() YSIZe() FXSIZe() FYSIZe() ASPECTratio() TEXT() NODraw "
                "B1Title() B2Title() L1Title() L2Title() T1Title() T2Title() R1Title() R2Title() PLAY()")
OVERALL_DATA = "XSCale() YSCale() BY()"

XSCALE_LOOK = {"noline", "off", "on", "alt", "noalt", "extend", "noextend", "fextend", "nofextend",
               "titlegap", "outergap", "lstyle", "lcolor", "lwidth", "lpattern", "lalign"}

PALETTE = ["#2f5d8a", "#c8553d", "#3f8f5f", "#7c5ba6", "#b5832a", "#555555"]
# Bar fills measured in the published EX9SDT Figure 3, rounded to 8-bit RGB.
BAR_FILLS = {"red*1.2": "#dd3333", "red*0.8": "#ff5c5c", "blue*0.8": "#5c5cff", "blue*1.2": "#3333dd"}
CAP_HALF = 3.0      # points, half the width of a cap
DOT_R = 2.2         # points, marker radius
LINE_W = 1.0
BY_PANEL_WIDTH = 120.0
STROKE_LOOK = {"lcolor", "lwidth", "lpattern", "mcolor"}
COLORS = {"black": "#000000", "gray": "#808080", "grey": "#808080",
          "white": "#ffffff", "blue": "#0000ff", "red": "#ff0000", "green": "#008000"}
TEXT_SIZES = {"medsmall": 7, "medium": 8, "medlarge": 10, "large": 12}
LINE_WIDTHS = {"thin": 0.5, "medium": LINE_W, "medthick": 1.25, "thick": 1.5}


# --- parsing --------------------------------------------------------------------

def _plot_type(word):
    low = word.lower()
    for full, k in PLOT_TYPES.items():
        if full.startswith(low) and len(low) >= k:
            return full
    raise Unsupported(f"twoway plot type {word}")


def _top_level_bars(s, start):
    """Index of the first top-level '||' at or after start, or -1."""
    for i, c, d, q in scan(s):
        if i >= start and not q and d == 0 and c == "|" and s[i:i + 2] == "||":
            return i
    return -1


def split_plots(rest):
    """Return (plot texts, trailing text). Handles '(plot) (plot)' and 'plot || plot' and mixes of both."""
    s = rest.strip()
    elems = []
    tail = ""
    i, n = 0, len(s)
    while i < n:
        while i < n and s[i].isspace():
            i += 1
        if i >= n:
            break
        if s.startswith("||", i):
            i += 2
            continue
        if s[i] == "(":
            j = _match(s, i)
            elems.append(s[i + 1:j])
            i = j + 1
            k = i
            while k < n and s[k].isspace():
                k += 1
            if k < n and s[k] not in "(|":
                tail = s[k:]
                break
            continue
        k = _top_level_bars(s, i)
        if k < 0:
            elems.append(s[i:])
            break
        elems.append(s[i:k])
        i = k + 2
    return elems, tail


def _classify(name, value, plot):
    """('look'|'data', canonical name) for one option; anything unlisted is refused."""
    tables = [("look", PLOT_LOOK), ("data", PLOT_DATA)] if plot else []
    tables += [("look", OVERALL_LOOK), ("data", OVERALL_DATA)]
    for kind, spec in tables:
        try:
            hit = opt_lookup({name: value}, spec)
        except StataError:
            continue
        return kind, next(iter(hit))
    raise Unsupported(f"twoway option {name}")


def _split_options(options, plot, *, strict=False):
    """Split options by scope, keeping only look options that affect rendering."""
    mine, overall = {}, {}
    overall_look = {"name", "title", "subtitle", "xtitle", "ytitle", "xlabel", "ylabel", "legend"}
    for name, value in options.items():
        kind, canon = _classify(name, value, plot)
        if kind == "look":
            if strict and not isinstance(value, str):
                raise Unsupported(f"twoway option {name}() requires an argument")
            if plot and (canon == "color" or canon in MARKER_LOOK or strict and canon in STROKE_LOOK):
                mine[canon] = value
            elif canon in overall_look or not plot and canon in {"scheme", "yline", "xtick", "xsize"}:
                overall[canon] = value
            elif strict:
                raise Unsupported(f"twoway option {name}")
            continue
        if canon == "by":
            if plot:
                raise Unsupported("twoway by()")
            overall[canon] = value
        elif canon in ("xscale", "yscale"):
            overall[canon] = value
        else:
            mine[canon] = value
    return mine, overall


def _number(text, what):
    try:
        return float(text.strip())
    except ValueError:
        raise Unsupported(f"twoway {what}({text.strip()})") from None


def _plot_data_options(mine, *, kind, grouped):
    out = {"sort": "sort" in mine, "cmissing": True, "base": 0.0, "barwidth": None}
    for k in ("horizontal", "recast", "connect"):
        if k in mine:
            raise Unsupported(f"twoway option {k}")
    for k in ("yaxis", "xaxis"):
        if k in mine and str(mine[k]).strip() != "1":
            raise Unsupported(f"twoway {k}({str(mine[k]).strip()})")
    if "cmissing" in mine:
        arg = str(mine["cmissing"]).strip().lower()
        if arg in ("y", "yes"):
            out["cmissing"] = True
        elif arg in ("n", "no"):
            out["cmissing"] = False
        else:
            raise Unsupported(f"twoway cmissing({arg})")
    if "base" in mine:
        out["base"] = _number(str(mine["base"]), "base")
    if "barwidth" in mine:
        out["barwidth"] = _number(str(mine["barwidth"]), "barwidth")
        if out["barwidth"] <= 0:
            raise StataError("barwidth() must be positive", 198)
    if "mlabel" in mine:
        out["marker_labels"] = mine
    if grouped or kind == "rspike":
        out.update(_layer_look(kind, mine))
    return out


def _color(value, option):
    color = str(value).strip().lower()
    if color in COLORS:
        return COLORS[color]
    if re.fullmatch(r"#[0-9a-f]{6}", color):
        return color
    raise Unsupported(f"twoway {option}({value})")


def _choice(value, option, choices):
    key = str(value).strip().lower()
    if key not in choices:
        raise Unsupported(f"twoway {option}({value})")
    return choices[key]


def _layer_look(kind, options):
    style = {}
    for opt in ("color", "lcolor"):
        if opt in options:
            style["color"] = _color(options[opt], opt)
    if "lpattern" in options and str(options["lpattern"]).strip().lower() != "solid":
        raise Unsupported(f"twoway {kind} lpattern({options['lpattern']})")
    if "lwidth" in options:
        if kind == "scatter":
            raise Unsupported("twoway scatter lwidth()")
        width = str(options["lwidth"]).strip().lower()
        width = LINE_WIDTHS[width] if width in LINE_WIDTHS else _number(width, "lwidth")
        if not math.isfinite(width) or not 0 < width <= 20:
            raise Unsupported(f"twoway {kind} lwidth({options['lwidth']})")
        style["width"] = width
    if "mcolor" in options:
        if kind == "scatter":
            color = _color(options["mcolor"], "mcolor")
            if "lcolor" in options and style["color"] != color:
                raise Unsupported("twoway scatter with different lcolor() and mcolor()")
            style["color"] = color
        elif kind != "line" or str(options["mcolor"]).strip().lower() != "none":
            raise Unsupported(f"twoway {kind} mcolor({options['mcolor']})")
    if "msymbol" in options:
        symbol = str(options["msymbol"]).strip().lower()
        if kind != "scatter" or symbol not in {"o", "none"}:
            raise Unsupported(f"twoway {kind} msymbol({options['msymbol']})")
        style["hide_markers"] = symbol == "none"
    return style


def _text_arg(arg):
    """First string of a title-like option: title("text", size(...)) -> text."""
    arg = arg.strip()
    m = re.match(r'`"(.*?)"\'', arg, re.S) or re.match(r'"([^"]*)"', arg)
    if m:
        return m.group(1)
    return arg.split(",")[0].strip()


_NUM = r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?"
_NUMLIST_TOKEN = re.compile(rf"({_NUM})(?:\(({_NUM})\)({_NUM}))?")
_LABEL_PAIR = re.compile(rf'\s*({_NUM})\s+"([^"\r\n]*)"(?=\s|$)')
_MAX_YTICKS = 1000


def _numlist(val, option, *, expand=False):
    """Read numbers and a(step)b. For a scale range, keep only each sequence's ends."""
    text = re.sub(r"\s*([()])\s*", r"\1", str(val).strip())
    tokens = [_NUMLIST_TOKEN.fullmatch(tok) for tok in text.split()]
    if not tokens or any(token is None for token in tokens):
        return None
    values = []
    for token in tokens:
        start, stride, stop = token.groups()
        a = float(start)
        if stride is None:
            values.append(a)
        else:
            step, b = float(stride), float(stop)
            if step == 0 or not all(map(math.isfinite, (a, step, b))):
                raise Unsupported(option)
            steps = (b - a) / step
            if not math.isfinite(steps) or steps < 0:
                raise Unsupported(option)
            last = math.floor(steps + 1e-9)
            if expand:
                if len(values) + last + 1 > _MAX_YTICKS:
                    raise Unsupported("twoway ylabel() has too many numeric ticks")
                # Keep exact decimal steps until conversion to plotting units, including a zero crossing.
                first, increment = Decimal(str(a)), Decimal(str(step))
                values.extend(float(first + i * increment) for i in range(last + 1))
            else:
                values.extend((a, a + step * last))
    if not all(map(math.isfinite, values)):
        raise Unsupported(option)
    return values


def _range_ends(val, which):
    option = f"{which}scale(range({str(val).strip()}))"
    values = _numlist(val, option)
    if values is None:
        raise Unsupported(option)
    return min(values), max(values)


def _numeric_yticks(arg):
    if not isinstance(arg, str):
        return None
    spec, suboptions = split_top(arg)
    if not _label_suboptions(suboptions):
        return None
    values = _numlist(spec, f"twoway ylabel({arg})", expand=True)
    if values is None:
        return None
    ticks = sorted(set(values))
    if len(ticks) > _MAX_YTICKS:
        raise Unsupported("twoway ylabel() has too many numeric ticks")
    return ticks


def _label_suboptions(text):
    if text is None:
        return True
    try:
        options = parse_options(text.lower())
    except StataError:
        return False
    return bool(options) and all(
        (name == "nogrid" and value is True) or (name == "labsize" and isinstance(value, str) and value.strip())
        for name, value in options.items()
    )


def _label_pairs(text):
    pairs = []
    remaining = text.strip()
    end = 0
    for match in _LABEL_PAIR.finditer(remaining):
        value = float(match[1])
        if match.start() != end or not math.isfinite(value) or len(pairs) == _MAX_YTICKS:
            return []
        pairs.append((value, match[2]))
        end = match.end()
    return pairs if end == len(remaining) else []


def _labelled_xticks(arg):
    if not isinstance(arg, str):
        return []
    spec, suboptions = split_top(arg)
    return _label_pairs(spec) if _label_suboptions(suboptions) else []


def _bar_legend(arg, plots):
    if not isinstance(arg, str) or any(plot["type"] not in ("bar", "rcap") for plot in plots):
        return []
    try:
        options = {name.lower(): value for name, value in parse_options(arg).items()}
    except StataError:
        return []
    order = options.get("order")
    if set(options) - {"order", "size"} or not isinstance(order, str):
        return []
    entries = _label_pairs(order)
    if any(not index.is_integer() or not 1 <= index <= len(plots)
           or plots[int(index) - 1]["type"] != "bar" for index, _ in entries):
        return []
    return [(int(index) - 1, label) for index, label in entries]


def _axis_scale(arg, which):
    out = {"log": False, "reverse": False, "range": None}
    for name, val in parse_options(arg or "").items():
        low = name.lower()
        if low == "log":
            out["log"] = True
        elif low in ("reverse", "rev"):
            out["reverse"] = True
        elif low in ("range", "r", "ra", "ran", "rang"):
            out["range"] = _range_ends(val, which)
        elif low in XSCALE_LOOK:
            continue
        else:
            raise Unsupported(f"{which}scale option {name}")
    return out


# --- data -----------------------------------------------------------------------

def _names(it, varlist):
    toks = varlist.split()
    for t in toks:
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*|[A-Za-z_*?~][A-Za-z0-9_*?~]*", t):
            raise Unsupported(f"twoway variable list item {t}")
    return it.ds.expand_varlist(toks)


def _col(it, name, mask):
    v = it.ds.find(name)
    if v.isstr:
        raise StataError("type mismatch", 109)
    return np.asarray(v.data, dtype=float)[mask]


def _scatter_labels(it, options, mask, valid):
    name = str(options["mlabel"]).strip()
    if options["mlabel"] is True or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
        raise Unsupported("twoway mlabel() requires one string variable")
    var = it.ds.find(name)
    if not var.isstr:
        raise Unsupported("twoway mlabel() requires a string variable")
    supported = {"msymbol": "none", "mlabposition": "3", "mlabcolor": "black", "mlabsize": "medsmall"}
    for key, value in options.items():
        if key in MARKER_LOOK and str(value).strip().lower() != supported.get(key):
            raise Unsupported(f"twoway mlabel() with {key}({value})")
    labels = [text.strip(" ") for text in np.asarray(var.data, dtype=object)[mask][valid]]
    if any(text and (not text.isascii() or not text.isprintable()) for text in labels):
        raise Unsupported("twoway mlabel() requires printable ASCII text")
    return {"labels": labels, "label_size": 7 if "mlabsize" in options else 8,
            "hide_markers": "msymbol" in options}


def _sorted_order(x, *cols):
    """Stable order by x. Rows that tie on x must agree on every plotted column, or the order is not settled."""
    order = np.argsort(x, kind="stable")
    xs = x[order]
    tie = (xs[1:] == xs[:-1]) & (xs[1:] < M.SYSMISS)
    for c in cols:
        cs = c[order]
        if np.any(tie & (cs[1:] != cs[:-1])):
            i = int(np.argmax(tie & (cs[1:] != cs[:-1])))
            raise Unsupported(f"twoway sort with several different values at x={gnum(float(xs[i]))}")
    return order


def _runs(valid):
    """(start, stop) of consecutive True runs."""
    out, i, n = [], 0, len(valid)
    while i < n:
        if valid[i]:
            j = i
            while j < n and valid[j]:
                j += 1
            out.append((i, j))
            i = j
        else:
            i += 1
    return out


def _plot_spec(it, kind, names, opts, mask):
    miss = lambda a: a >= M.SYSMISS
    marker_labels = opts.get("marker_labels")
    if marker_labels and (kind != "scatter" or len(names) != 2):
        raise Unsupported("twoway mlabel() requires scatter with one y variable and one x variable")
    if kind == "bar":
        if len(names) != 2:
            raise StataError("bar needs one y variable and one x variable", 102 if len(names) < 2 else 103)
    elif kind in ("rcap", "rspike", "rarea"):
        if len(names) != 3:
            raise StataError(f"{kind} needs two y variables and one x variable", 102 if len(names) < 3 else 103)
    elif len(names) < 2:
        raise StataError("a plot needs at least one y variable and one x variable", 102)
    xname = names[-1]
    x = _col(it, xname, mask)
    ys = [_col(it, n, mask) for n in names[:-1]]
    spec = {"type": kind, "xname": xname, "ynames": names[:-1]}
    if kind == "scatter":
        spec["series"] = []
        for n, y in zip(names[:-1], ys):
            ok = ~(miss(x) | miss(y))
            series = {"name": n, "x": x[ok], "y": y[ok]}
            if marker_labels:
                series.update(_scatter_labels(it, marker_labels, mask, ok))
            for key in ("color", "hide_markers"):
                if key in opts:
                    series[key] = opts[key]
            spec["series"].append(series)
    elif kind in ("line", "connected"):
        spec["series"] = []
        style = {key: opts[key] for key in ("color", "width") if key in opts}
        for n, y in zip(names[:-1], ys):
            xx, yy = x, y
            if opts["sort"]:
                order = _sorted_order(x, y)
                xx, yy = x[order], y[order]
            valid = ~(miss(xx) | miss(yy))
            if opts["cmissing"]:        # cmissing(y), the default: a missing value breaks the line
                segs = [(xx[a:b], yy[a:b]) for a, b in _runs(valid)]
            else:                       # cmissing(n): connect across the missing values
                segs = [(xx[valid], yy[valid])] if valid.any() else []
            spec["series"].append({"name": n, "segs": segs, **style})
    elif kind == "bar":
        y = ys[0]
        ok = ~(miss(x) | miss(y))
        xx, yy = x[ok], y[ok]
        ux = np.unique(xx)
        uy = np.empty(len(ux))
        for i, v in enumerate(ux):
            vals = yy[xx == v]
            if np.any(vals != vals[0]):
                raise Unsupported(f"twoway bar with several different bars at x={gnum(float(v))}")
            uy[i] = vals[0]
        spec.update(x=ux, y=uy, base=opts["base"], barwidth=opts["barwidth"])
    elif kind == "rcap":
        ok = ~(miss(x) | miss(ys[0]) | miss(ys[1]))
        rows = np.unique(np.column_stack([x[ok], ys[0][ok], ys[1][ok]]), axis=0) if ok.any() else np.empty((0, 3))
        spec.update(x=rows[:, 0], y1=rows[:, 1], y2=rows[:, 2])
    else:  # rarea or rspike
        xx, a, b = x, ys[0], ys[1]
        if opts["sort"]:
            order = _sorted_order(x, a, b)
            xx, a, b = x[order], a[order], b[order]
        ok = ~(miss(xx) | miss(a) | miss(b))
        spec.update(x=xx[ok], y1=a[ok], y2=b[ok])
        if kind == "rspike":
            spec.update({key: opts[key] for key in ("color", "width") if key in opts})
    return spec


def _label_of(it, name):
    v = it.ds.find(name)
    return v.label or v.name


def build(it, rest):
    elems, tail = split_plots(rest)
    if not elems:
        raise StataError("nothing to plot", 198)
    tp = parse_standard(tail, using=False) if tail.strip() else None
    overall_opts = {}
    overall_mask = np.ones(it.ds.N, dtype=bool)
    if tp is not None:
        if tp.varlist.strip() or tp.weight:
            raise StataError("invalid syntax", 198)
        overall_mask = row_mask(it, tp)
        grouped = any(name.lower() == "by" for name in tp.options)
        _, ov = _split_options(tp.options, plot=False, strict=grouped)
        overall_opts.update(ov)
    plots = []
    by = overall_opts.get("by")
    grouped_layers = []
    if by is not None:
        group_var = _by_variable(it, by)
    for text in elems:
        m = re.match(r"\s*([A-Za-z_]\w*)\s*(.*)$", text, re.S)
        if not m:
            raise StataError("invalid syntax", 198)
        kind = _plot_type(m.group(1))
        p = parse_standard(m.group(2), using=False)
        if p.weight:
            raise Unsupported("twoway plot with weights")
        mine, ov = _split_options(p.options, plot=True, strict=by is not None or kind == "rspike")
        overall_opts.update(ov)
        opts = _plot_data_options(mine, kind=kind, grouped=by is not None)
        mask = overall_mask & row_mask(it, p)
        names = _names(it, p.varlist)
        if by is not None:
            if kind not in ("scatter", "line", "rspike"):
                raise Unsupported(f"twoway by() with plot type {kind}")
            grouped_layers.append((kind, names, opts, mask))
            continue
        spec = _plot_spec(it, kind, names, opts, mask)
        if kind == "bar" and (fill := BAR_FILLS.get(str(mine.get("color", "")).strip().lower())):
            spec["color"] = fill
        plots.append(spec)
    name = _text_arg(overall_opts["name"]) if "name" in overall_opts else None
    if by is not None:
        return _build_grouped(it, group_var, grouped_layers, overall_opts), name
    return _plot_graph(it, plots, overall_opts), name


def _plot_graph(it, plots, overall_opts):
    g = {"kind": "twoway", "plots": plots}
    g["xscale"] = _axis_scale(overall_opts.get("xscale", ""), "x")
    g["yscale"] = _axis_scale(overall_opts.get("yscale", ""), "y")
    if (ticks := _numeric_yticks(overall_opts.get("ylabel"))) is not None:
        g["numeric_yticks"] = ticks
    ticks = _labelled_xticks(overall_opts.get("xlabel"))
    if ticks and not (g["xscale"]["log"] and any(value <= 0 for value, _ in ticks)):
        g["labelled_xticks"] = ticks
    if (legend := _bar_legend(overall_opts.get("legend"), plots)):
        g["bar_legend"] = legend
    xnames = [pl["xname"] for pl in plots]
    ynames = []
    for pl in plots:
        for n in pl["ynames"]:
            if n not in ynames:
                ynames.append(n)
    g["xlab"] = _text_arg(overall_opts["xtitle"]) if "xtitle" in overall_opts else _label_of(it, xnames[0])
    g["ylab"] = (_text_arg(overall_opts["ytitle"]) if "ytitle" in overall_opts
                 else (_label_of(it, ynames[0]) if len(ynames) == 1 else ""))
    g["title"] = _text_arg(overall_opts["title"]) if "title" in overall_opts else ""
    if not any(_points(pl) for pl in plots):
        raise Unsupported("twoway with no plottable points")
    return g


def _by_variable(it, argument):
    if not isinstance(argument, str):
        raise Unsupported("twoway by()")
    name, tail = split_top(argument)
    if not re.fullmatch(r"[A-Za-z_]\w*", name.strip(), re.ASCII) or not tail:
        raise Unsupported("twoway by() requires one numeric variable and rows(1)")
    options = parse_options(tail)
    option_names = {"r": "rows", "rows": "rows", "legend": "legend", "note": "note", "title": "title"}
    if any(key.lower() not in option_names for key in options):
        unknown = next(key for key in options if key.lower() not in option_names)
        raise Unsupported(f"twoway by() option {unknown}")
    keys = [option_names[key.lower()] for key in options]
    if len(keys) != len(set(keys)):
        raise Unsupported("twoway by() with repeated options")
    options = dict(zip(keys, options.values()))
    if str(options.get("rows", "")).strip() != "1":
        raise Unsupported("twoway by() requires rows(1)")
    witnessed = {
        "legend": r"off",
        "note": r'""',
        "title": r'"",\s*size\(large\)\s+position\(11\)',
    }
    for option, pattern in witnessed.items():
        if option in options and not re.fullmatch(pattern, str(options[option]).strip(), re.I):
            raise Unsupported(f"twoway by() with {option}({options[option]})")
    variable = it.ds.find(name.strip())
    if variable.isstr:
        raise Unsupported("twoway by() requires one numeric variable")
    return variable, str(options.get("legend", "")).strip().lower() == "off"


def _grouped_suboptions(option, text, spec):
    parsed = {}
    expects_arg = {key.removesuffix("()").lower(): key.endswith("()") for key in spec.split()}
    for key, value in parse_options(text or "").items():
        try:
            canonical, = opt_lookup({key: value}, spec)
        except StataError:
            raise Unsupported(f"twoway {option}() suboption {key}") from None
        if expects_arg.get(canonical) != isinstance(value, str):
            raise Unsupported(f"twoway {option}() suboption {key}")
        if canonical in parsed:
            raise Unsupported(f"twoway {option}() repeated suboption {key}")
        parsed[canonical] = value
    return parsed


def _grouped_text_style(options, size, color):
    return (_choice(options[size], size, TEXT_SIZES) if size in options else 8,
            _color(options[color], color) if color in options else "#000000")


def _grouped_axis_options(overall, axis):
    style = {}
    title = f"{axis}title"
    label = f"{axis}label"
    if title in overall:
        _, sub = split_top(overall[title])
        opts = _grouped_suboptions(title, sub, "size() color()")
        if opts:
            style[f"{axis}title_style"] = _grouped_text_style(opts, "size", "color")
    if label not in overall:
        return style
    values, sub = split_top(overall[label])
    allowed = "labsize() labcolor() " + ("tlength()" if axis == "x" else "format() nogrid")
    opts = _grouped_suboptions(label, sub, allowed)
    if opts:
        style[f"{axis}tick_style"] = _grouped_text_style(opts, "labsize", "labcolor")
    if axis == "x":
        ticks = _label_pairs(values)
        if not ticks:
            raise Unsupported("twoway by() xlabel() requires labelled numeric ticks")
        style["labelled_xticks"] = ticks
        if "tlength" in opts:
            length = _number(opts["tlength"], "tlength")
            if not math.isfinite(length) or not 0 <= length <= 10:
                raise Unsupported(f"twoway xlabel() tlength({length})")
            style["xtick_length"] = length
    else:
        ticks = _numeric_yticks(values)
        if not ticks:
            raise Unsupported("twoway by() ylabel() requires numeric ticks")
        style["numeric_yticks"] = ticks
        if "format" in opts:
            if opts["format"].strip() != "%3.1f":
                raise Unsupported(f"twoway ylabel() format({opts['format']})")
            style["ytick_format"] = opts["format"].strip()
    return style


def _grouped_look(overall):
    style = _grouped_axis_options(overall, "x") | _grouped_axis_options(overall, "y")
    if "scheme" in overall and overall["scheme"].strip().lower() != "plotplain":
        raise Unsupported(f"twoway by() scheme({overall['scheme']})")
    if "subtitle" in overall:
        text, tail = split_top(overall["subtitle"])
        if text.strip() or not tail:
            raise Unsupported("twoway by() with a custom subtitle")
        opts = _grouped_suboptions("subtitle", tail, "size()")
        style["title_style"] = _grouped_text_style(opts, "size", "color")
    for option in ("xtick", "yline"):
        if option not in overall:
            continue
        values = _numlist(overall[option], option, expand=True)
        if not values or len(values) > _MAX_YTICKS:
            raise Unsupported(f"twoway by() {option}({overall[option]})")
        if option == "xtick":
            style["extra_xticks"] = sorted(set(values))
        else:
            style["refs"] = [("y", value) for value in values]
    return style


def _grouped_point_legend(text, plots):
    # label() repeats; parse_options() would collapse those entries into one.
    labels = {}
    settings = []
    start = 0
    for end, char, depth, quoted in scan(text):
        if char != ")" or depth or quoted:
            continue
        clause = text[start:end + 1].strip()
        start = end + 1
        match = re.fullmatch(r'label\s*\(\s*([1-9]\d*)\s+"([^"]+)"\s*\)', clause, re.I)
        if match is None:
            settings.append(clause)
            continue
        index, label = int(match[1]), match[2]
        if index in labels or not label.strip() or not label.isascii() or not label.isprintable():
            raise Unsupported("twoway legend() label() requires a distinct layer and printable text")
        labels[index] = label
    if text[start:].strip():
        raise Unsupported("twoway legend() suboptions")
    opts = _grouped_suboptions("legend", " ".join(settings), "POSition() COLs() title() order()")
    order = opts.get("order", "").split()
    if (opts.get("position", "").strip() != "6" or opts.get("cols", "").strip() != "2"
            or opts.get("title", '""').strip() != '""'
            or len(order) != 2 or len(set(order)) != 2 or set(order) != {str(i) for i in labels}):
        raise Unsupported("twoway legend() requires position(6), cols(2), blank title and two ordered labels")
    keys = []
    for token in order:
        index = int(token)
        if index > len(plots):
            raise Unsupported(f"twoway legend() order({index})")
        plot = plots[index - 1]
        series = plot.get("series", ())
        if plot["type"] != "scatter" or len(series) != 1 or series[0].get("hide_markers"):
            raise Unsupported(f"twoway legend() order({index}) requires a single visible scatter series")
        palette_index = sum(len(p.get("series", [p])) for p in plots[:index - 1])
        keys.append((series[0].get("color", PALETTE[palette_index % len(PALETTE)]), labels[index]))
    return keys


def _build_grouped(it, variable, layers, overall):
    from . import graph as G

    variable, hide_legend = variable
    if "title" in overall:
        raise Unsupported("twoway by() with overall title()")
    if hide_legend and "legend" in overall:
        raise Unsupported("twoway by() with both legend(off) and overall legend()")
    style = _grouped_look(overall)
    group = np.asarray(variable.data, dtype=float)
    selected = np.logical_or.reduce([mask for _, _, _, mask in layers])
    levels = np.unique(group[selected])
    if not len(levels) or np.any(~np.isfinite(levels) | (levels >= M.SYSMISS)):
        raise Unsupported("twoway by() requires nonmissing groups in the selected rows")
    width = BY_PANEL_WIDTH * len(levels)
    if "xsize" in overall:
        width = 72 * _number(overall["xsize"], "xsize")
    panel_width = width / len(levels)
    if not math.isfinite(width) or width > G.MAX_COMBINED_CANVAS_PT or panel_width < 60:
        raise Unsupported("twoway by() xsize() leaves no room for the one-row panels")
    labels = it.ds.value_labels.get(variable.vlabel, {})
    panels = []
    for level in levels:
        in_group = group == level
        plots = [_plot_spec(it, kind, names, options, mask & in_group)
                 for kind, names, options, mask in layers]
        panel = _plot_graph(it, plots, overall)
        caption = labels.get(level, gnum(level, 9))
        if not caption.isascii() or not caption.isprintable() or len(caption) > 14:
            raise Unsupported("twoway by() requires short printable ASCII panel headings")
        panel.update(style, title=caption, width=panel_width)
        panels.append(panel)
    xs, ys, _ = zip(*(_axis_inputs(panel) for panel in panels))
    xscale, yscale = panels[0]["xscale"], panels[0]["yscale"]
    if any(scale["log"] or scale["reverse"] for scale in (xscale, yscale)):
        raise Unsupported("twoway by() requires linear, unreversed axes")
    axes = (_axis(np.concatenate(xs), xscale, "x"), _axis(np.concatenate(ys), yscale, "y"))
    for index, panel in enumerate(panels):
        panel.update(shared_axes=axes, show_y_labels=index == 0)
    footer = []
    bottom = 0
    if "legend" in overall and overall["legend"].strip().lower() != "off":
        keys = _grouped_point_legend(overall["legend"], panels[0]["plots"])
        footer.extend(_point_legend_shapes(keys, width))
        bottom += G.BOTTOM_TITLE_STEP
    if "xtitle" in overall and panels[0]["xlab"]:
        footer.append(("text", width / 2, 8 + bottom, panels[0]["xlab"], "c",
                       *style.get("xtitle_style", (8,))))
        bottom += G.BOTTOM_TITLE_STEP
        for panel in panels:
            panel["xlab"] = ""
    for panel in panels:
        panel["canvas"] = (panel_width, G.H_PT - bottom)
    return {"kind": "combine", "children": panels, "rows": 1, "cols": len(panels),
            "title": "", "colfirst": False, "bounded": True, "footer": (footer, bottom),
            "canvas": (width, G.H_PT)}


def _points(pl):
    k = pl["type"]
    if k == "scatter":
        return sum(len(s["x"]) for s in pl["series"])
    if k in ("line", "connected"):
        return sum(len(a) for s in pl["series"] for a, _ in s["segs"])
    return len(pl["x"])


@command("twoway", 2)
def cmd_twoway(it, rest):
    draw(it, rest)


# `line y x, ...` and `scatter y x, ...` typed alone are the one-plot twoway: same parsing, same refusals.
# Full words only: `sc` already resolves to `scalar` here (1 census echo of `sc` against 1,435 of scalar forms).
@command("line", 4)
def cmd_line(it, rest):
    draw(it, "line " + rest)


@command("scatter", 7)
def cmd_scatter(it, rest):
    draw(it, "scatter " + rest)


def draw(it, rest, check=None):
    g, name = build(it, rest)
    if check is not None:   # a caller's refusal runs before anything is stored
        check(g)
    if g["kind"] == "combine":
        from .graph import _publish_combine

        _publish_combine(it, g, name or "Graph")
        return
    layout(g)       # refuse here, at the call, what cannot be drawn (log scale with values <= 0)
    graphs = it.__dict__.setdefault("graphs", {})
    graphs[name or "Graph"] = g
    it.graph = g


# --- layout ---------------------------------------------------------------------

# Documented default: one x unit per bar, whatever the spacing of x (barwidth(1)).
DEFAULT_BARWIDTH = 1.0


def _collect(g):
    """x values, y values and the flags the axes need, in data units."""
    xs, ys = [], []
    has_bar = False
    for pl in g["plots"]:
        k = pl["type"]
        if k == "scatter":
            for s in pl["series"]:
                xs.append(s["x"])
                ys.append(s["y"])
        elif k in ("line", "connected"):
            for s in pl["series"]:
                for a, b in s["segs"]:
                    xs.append(a)
                    ys.append(b)
        elif k == "bar":
            has_bar = True
            w = pl["barwidth"] or DEFAULT_BARWIDTH
            xs.append(pl["x"] - w / 2)
            xs.append(pl["x"] + w / 2)
            ys.append(pl["y"])
            ys.append(np.array([pl["base"]]))
        elif pl.get("horizontal"):      # coefplot's horizontal intervals: x holds the position on y
            ys.append(pl["x"])
            xs.append(pl["y1"])
            xs.append(pl["y2"])
        else:
            xs.append(pl["x"])
            ys.append(pl["y1"])
            ys.append(pl["y2"])
    for axis, v in g.get("refs", ()):
        (ys if axis == "y" else xs).append(np.array([v]))
    cat = lambda a: np.concatenate(a) if a else np.empty(0)
    return cat(xs), cat(ys), has_bar


def _axis(vals, scale, which, pad_lo=0.05, pad_hi=0.05):
    """(lo, hi, transform) in plotting units. Log axes work on log10."""
    if scale["log"]:
        lim = list(vals)
        if scale["range"]:
            lim += list(scale["range"])
        if any(v <= 0 for v in lim):
            raise Unsupported(f"twoway {which}scale(log) with values <= 0")
        tf = math.log10
    else:
        tf = float
    lo, hi = tf(float(np.min(vals))), tf(float(np.max(vals)))
    if scale["range"]:
        a, b = (tf(v) for v in scale["range"])
        lo, hi = min(lo, a, b), max(hi, a, b)
    if hi == lo:
        d = abs(hi) * 0.1 or 1.0
        lo, hi = lo - d, hi + d
    span = hi - lo
    return lo - pad_lo * span, hi + pad_hi * span, tf


def _log_ticks(lo, hi):
    out = []
    for e in range(math.floor(lo), math.ceil(hi) + 1):
        for m in (1, 2, 5) if hi - lo < 2.5 else (1,):
            v = math.log10(m * 10.0 ** e)
            if lo - 1e-9 <= v <= hi + 1e-9:
                out.append((v, gnum(m * 10.0 ** e, 9)))
    return out


def _hollow_dot(x, y, color, tag):
    points = [(x + DOT_R * math.cos(a), y + DOT_R * math.sin(a))
              for a in np.linspace(0, 2 * math.pi, 17)]
    return [("fill", points, "#ffffff", None), ("poly", points, color, LINE_W, tag)]


def _point_legend_shapes(keys, width):
    # Reserve a full em per printable character so even wide labels fit.
    key_widths = [14 + 8 * len(label) for _, label in keys]
    gap = 20
    row_width = sum(key_widths) + gap * (len(keys) - 1)
    if row_width > width - 16:
        raise Unsupported("twoway scatter legend exceeds the graph canvas")
    left = (width - row_width) / 2
    shapes = []
    for (color, label), key_width in zip(keys, key_widths):
        shapes.append(("dot", left + 4, 10, color, None))
        shapes.append(("text", left + 14, 8, label, "l"))
        left += key_width + gap
    return shapes


def _axis_inputs(g):
    xs, ys, has_bar = _collect(g)
    if labelled_xticks := g.get("labelled_xticks"):
        xs = np.append(xs, [value for value, _ in labelled_xticks])
    if extra_xticks := g.get("extra_xticks"):
        xs = np.append(xs, extra_xticks)
    if (numeric_yticks := g.get("numeric_yticks")) is not None:
        ys = np.append(ys, (numeric_yticks[0], numeric_yticks[-1]))
    return xs, ys, has_bar


def layout(g, *, width=None, top_extra=0, frame=None, label_size=8, sheet=None):
    from . import graph as G
    W, H, L, R, B, T = width or G._canvas_width(g), G.H_PT, G.L, G.R, G.B, G.T + top_extra
    if frame is not None:
        W, H, L = frame
    shared_axes = g.get("shared_axes")
    if shared_axes:
        if frame is not None:
            raise Unsupported("twoway shared axes inside a framed panel")
        H = G._canvas_height(g)
        L, R, T = (38.0 if g["ylab"] else 29.0), 10.0, T + 4
        if W < BY_PANEL_WIDTH:
            L, R = 22.0, 7.0
    bottom_titles = g.get("b2title_lines", ())
    extra = G.BOTTOM_TITLE_STEP * len(bottom_titles)
    # Add the space below the existing plot, preserving its coordinates from the top.
    H += extra
    B += extra
    point_legend = g.get("point_legend", ())
    if point_legend:
        # Reserve a row below the axis labels within the panel.
        extra += G.BOTTOM_TITLE_STEP
        B += G.BOTTOM_TITLE_STEP
    legend = g.get("bar_legend", ())
    if legend:
        legend_w = 22 + 5.4 * max(len(label) for _, label in legend)
        if legend_w <= W / 2 and len(legend) * 14 <= H - B - T:
            R += legend_w
        else:
            legend = ()
    headings = g.get("category_headings", ())
    if headings and frame is None:
        labels = g["yticks"] + headings
        L = max(L, 16 + 6.0 * max(len(text) for _, text in labels))
        T += 3
        if L > W * 0.65 or len(labels) * 9 > H - B - T:
            raise Unsupported("coefplot matrix labels exceed the graph canvas")
    labelled_xticks = g.get("labelled_xticks")
    numeric_yticks = g.get("numeric_yticks")
    if shared_axes:
        (xlo, xhi, xtf), (ylo, yhi, ytf) = shared_axes
    else:
        xs, ys, has_bar = _axis_inputs(g)
        ylo_pad = 0.0 if has_bar and float(np.min(ys)) >= min(pl["base"] for pl in g["plots"] if pl["type"] == "bar") \
            and not g["yscale"]["range"] else 0.05
        xlo, xhi, xtf = _axis(xs, g["xscale"], "x")
        if has_bar and g["yscale"]["log"]:
            raise Unsupported("twoway bar with a log y scale")
        ylo, yhi, ytf = _axis(ys, g["yscale"], "y", pad_lo=ylo_pad)
    xrev = g["xscale"]["reverse"]
    yrev = g["yscale"]["reverse"]

    def fx(v):
        f = (xtf(v) - xlo) / (xhi - xlo)
        return L + (1 - f if xrev else f) * (W - L - R)

    def fy(v):
        f = (ytf(v) - ylo) / (yhi - ylo)
        return B + (1 - f if yrev else f) * (H - B - T)

    def xinv(px):
        f = (px - L) / (W - L - R)
        u = xlo + (1 - f if xrev else f) * (xhi - xlo)
        return 10.0 ** u if g["xscale"]["log"] else u

    def yinv(py):
        f = (py - B) / (H - B - T)
        u = ylo + (1 - f if yrev else f) * (yhi - ylo)
        return 10.0 ** u if g["yscale"]["log"] else u

    shapes = []
    if "canvas_fill" in g:
        shapes.append(("fill", [(0, 0), (W, 0), (W, H), (0, H)], g["canvas_fill"], None))
    bar_colors = {}
    color_i = 0
    for pi, pl in enumerate(g["plots"]):
        k = pl["type"]
        if k in ("scatter", "line", "connected"):
            for s in pl["series"]:
                col = s.get("color", PALETTE[color_i % len(PALETTE)])
                color_i += 1
                if k == "scatter":
                    segs, dots = [], [(s["x"], s["y"])]
                else:
                    segs = s["segs"]
                    dots = segs if k == "connected" else []
                for a, b in segs:
                    if len(a) > 1:
                        shapes.append(("poly", [(fx(u), fy(v)) for u, v in zip(a, b)], col, s.get("width", LINE_W),
                                       ("line", pi, a, b)))
                if not s.get("hide_markers"):
                    for a, b in dots:
                        hollow = s.get("hollow", repeat(False))
                        for u, v, open_marker in zip(a, b, hollow):
                            if open_marker and sheet is not None:
                                shapes.append(("ring", fx(u), fy(v), 3.2, sheet, col, 1.2))
                            elif open_marker:
                                shapes.extend(_hollow_dot(fx(u), fy(v), col, ("hollow", pi, float(u), float(v))))
                            else:
                                dot = ("dot", fx(u), fy(v), col, ("dot", pi, float(u), float(v)))
                                shapes.append(dot + (s["radius"],) if "radius" in s else dot)
                if "labels" in s:
                    size = s["label_size"]
                    for u, v, text in zip(s["x"], s["y"], s["labels"]):
                        if text:
                            # The text primitive takes a baseline, below the centre of the glyphs.
                            shapes.append(("text", fx(u) + 0.55 * size, fy(v) - 0.35 * size, text, "l", size))
        elif k == "bar":
            col = pl.get("color", PALETTE[color_i % len(PALETTE)])
            bar_colors[pi] = col
            color_i += 1
            w = pl["barwidth"] or DEFAULT_BARWIDTH
            for u, v in zip(pl["x"], pl["y"]):
                x0, x1 = fx(u - w / 2), fx(u + w / 2)
                y0, y1 = fy(pl["base"]), fy(v)
                shapes.append(("rect", min(x0, x1), min(y0, y1), abs(x1 - x0), abs(y1 - y0), col,
                               ("bar", pi, float(u), float(v), pl["base"])))
        elif k in ("rcap", "rspike"):
            col = pl.get("color", "#222222")
            stroke = pl.get("width", LINE_W)
            color_i += 1
            for u, a, b in zip(pl["x"], pl["y1"], pl["y2"]):
                tag = (k, pi, float(u), float(a), float(b))
                if pl.get("horizontal"):
                    py, qa, qb = fy(u), fx(a), fx(b)
                    shapes.append(("line", qa, py, qb, py, col, stroke, tag))
                    if k == "rcap":
                        shapes.append(("line", qa, py - CAP_HALF, qa, py + CAP_HALF, col, stroke, tag))
                        shapes.append(("line", qb, py - CAP_HALF, qb, py + CAP_HALF, col, stroke, tag))
                    continue
                px, pa, pb = fx(u), fy(a), fy(b)
                shapes.append(("line", px, pa, px, pb, col, stroke, tag))
                if k == "rcap":
                    shapes.append(("line", px - CAP_HALF, pa, px + CAP_HALF, pa, col, stroke, tag))
                    shapes.append(("line", px - CAP_HALF, pb, px + CAP_HALF, pb, col, stroke, tag))
        else:  # rarea
            col = PALETTE[color_i % len(PALETTE)]
            color_i += 1
            if len(pl["x"]) > 1:
                top = [(fx(u), fy(v)) for u, v in zip(pl["x"], pl["y1"])]
                bot = [(fx(u), fy(v)) for u, v in zip(pl["x"], pl["y2"])]
                shapes.append(("fill", top + bot[::-1], col, ("rarea", pi, pl["x"], pl["y1"], pl["y2"])))
    refs = []
    ref_color = g.get("reference_color", "#888888")
    for axis, v in g.get("refs", ()):
        if axis == "y":
            refs.append(("line", L, fy(v), W - R, fy(v), ref_color, 0.5, ("ref", "y", v)))
        else:
            x, top = fx(v), H - T
            tag = ("ref", "x", v)
            if frame is not None:
                refs.append(("line", x, B, x, top, ref_color, 0.5, tag, (3, 3)))
            elif g.get("dashed_x_reference"):
                # Lay out the medium dashes once so every export uses the same stroke geometry.
                for offset in range(0, math.ceil(top - B), 8):
                    refs.append(("line", x, B + offset, x, min(B + offset + 5, top), ref_color, 0.5, tag))
            else:
                refs.append(("line", x, B, x, top, ref_color, 0.5, tag))
    if shared_axes:
        background = int("canvas_fill" in g)
        shapes[background:background] = refs
    else:
        shapes = refs + shapes if headings else shapes + refs
    # axes
    shapes.append(("line", L, B, W - R, B, None, 0.5, None))
    if frame is None:
        shapes.append(("line", L, B, L, H - T, None, 0.5, None))
    if labelled_xticks:
        xt = labelled_xticks
    elif g["xscale"]["log"]:
        xt = [(v, t) for v, t in _log_ticks(xlo, xhi)]
        xt = [(10.0 ** v, t) for v, t in xt]
    else:
        xt = [(v, gnum(v, 9)) for v in G._ticks(xlo, xhi)]
    if numeric_yticks is not None:
        display = g.get("ytick_format")
        yt = [(v, fmt_num(v, display).strip() if display else gnum(v, 9)) for v in numeric_yticks]
    elif g["yscale"]["log"]:
        yt = [(10.0 ** v, t) for v, t in _log_ticks(ylo, yhi)]
    else:
        yt = [(v, gnum(v, 9)) for v in G._ticks(ylo, yhi)]
    xt = g.get("xticks", xt)        # named categories (coefplot)
    yt = g.get("yticks", yt)
    if g.get("dotted_ygrid"):
        # Use line primitives to carry the same grid into every export format.
        offsets = range(0, math.ceil(W - R - L), 4)
        if len(offsets) * (len(yt) - 1) > G.GPH_DRAW_LIMIT:
            raise Unsupported("twoway grid has too many marks")
        grid = [("line", L + offset, fy(v), min(L + offset + 1, W - R), fy(v), "#cccccc", 0.5, None)
                for v, _ in yt[1:] for offset in offsets]
        background = int("canvas_fill" in g)
        shapes[background:background] = grid
    for v in g.get("xminor", ()):
        shapes.append(("line", fx(v), B, fx(v), B - 2, None, 0.5, None))
    xtick_style = g.get("xtick_style", ())
    line_step = (xtick_style[0] if xtick_style else 8) + 2
    tick_length = g.get("xtick_length", 4)
    labelled = {v for v, _ in xt}
    for v in g.get("extra_xticks", ()):
        if v not in labelled:
            shapes.append(("line", fx(v), B, fx(v), B - tick_length, None, 0.5, None))
    for v, t in xt:
        if tick_length and (frame is None or ("x", v) not in g["refs"]):
            shapes.append(("line", fx(v), B, fx(v), B - tick_length, None, 0.5, None))
        if frame is None:
            lines = t if isinstance(t, tuple) else (t,)
            for index, line in enumerate(lines):
                shapes.append(("text", fx(v), B - 14 - index * line_step, line, "c", *xtick_style))
        else:
            shapes.append(("text", fx(v), B - 14, t, "c", 11))
    if frame is None:
        if g.get("show_y_labels", True):
            for v, t in yt:
                shapes.append(("line", L, fy(v), L - 4, fy(v), None, 0.5, None))
                shapes.append(("text", L - 6, fy(v) - 3, t, "r", *g.get("ytick_style", ())))
        for v, label in headings:
            shapes.append(("text", 10, fy(v) - 2, label, "l"))
            shapes.append(("line", L, fy(v), W - R, fy(v), g["category_rule_color"], 0.5, None))
    else:
        if L:
            for v, text in yt:
                shapes.append(("text", 20, fy(v) - 4, text, "l", label_size))
            for v, text in headings:
                shapes.append(("text", 12, fy(v) - 4, text, "l", label_size, None, True))
        for v, _ in headings:
            shapes.append(("line", L, fy(v), W - R, fy(v), g["category_rule_color"], 0.5, None))
    if g.get("reference_marker") and frame is None:
        shapes.extend(_hollow_dot(L + 3, H - 10 - top_extra, g["reference_marker"], None))
        shapes.append(("text", L + 10, H - 12 - top_extra, "Reference level", "l"))
    legend_x = W - R + 12
    legend_y = (B + H - T + (len(legend) - 1) * 14) / 2
    for index, label in legend:
        shapes.append(("rect", legend_x, legend_y - 3, 9, 6, bar_colors[index], None))
        shapes.append(("text", legend_x + 14, legend_y - 3, label, "l"))
        legend_y -= 14
    if point_legend:
        shapes.extend(_point_legend_shapes(point_legend, W))
    if g["xlab"]:
        # The axis title keeps its size; only the space below it grows.
        shapes.append(("text", (L + W - R) / 2, 8 + extra, g["xlab"], "c"))
    shapes.extend(G._bottom_title_shapes(g, W, extra))
    if g["ylab"] and g.get("show_y_labels", True):
        title_x = 6 if shared_axes and W < BY_PANEL_WIDTH else 12
        shapes.append(("vtext", title_x, (B + H - T) / 2, g["ylab"], *g.get("ytitle_style", ())))
    if g["title"]:
        shapes.append(("text", W / 2, H - 14, g["title"], "c", *g.get("title_style", ())))
    if shared_axes:
        # The saved drawing can be scaled as one child by a later graph combine.
        shapes = [shape + (8,) if shape[0] == "text" and len(shape) == 5 else shape for shape in shapes]
    g["view"] = {"xinv": xinv, "yinv": yinv, "fx": fx, "fy": fy}
    return shapes
