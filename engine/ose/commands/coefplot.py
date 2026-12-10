"""coefplot: coefficients and confidence intervals from stored or active estimates, drawn by our renderer.

What must be right are the plotted values: which estimates, which coefficients, each point estimate and the two
ends of its interval. The layout is ours (docs/estimators/graphs.md, "coefplot"): coefficient k of C sits at
position k, and plot p of P sharing that coefficient is shifted by (p - (P + 1) / 2) * 0.6 / P, so the points never
overlap and stay within 0.3 of their coefficient. A plot's own offset(#) replaces that shift; nooffsets sets it to 0.

The interval is the one the estimation's own table printed: b +/- q * sqrt(V[j,j]) with q the t quantile on
e(df_r) when the result carries a residual df (regress, reghdfe), else the normal quantile (logit, margins).

Refused (Unsupported), because the drawn set or values would rest on a rule no open log settles:
- no keep() and no drop() outside teffects results: whether the constant is drawn;
- a drawn coefficient with zero variance, unless it is explicit stored reference metadata in the named factor form;
- by options, several models in one plot, transforms (eform, rescale, transform), several levels,
  equation-qualified names, and any option the tables below do not list;
- subgraphs whose last segment has plots and options (are they the subgraph's or global?), an empty subgraph, and
  any subgraph option other than bylabel() and look options.

Subgraphs (`a || b || , global options`) are one panel each, titled by bylabel(), on a shared value axis, in the
graph combine grid (cols = ceil(sqrt(n))).
"""
import math
import re
from fnmatch import fnmatchcase
from itertools import groupby

import numpy as np
from scipy import stats as SS

from ..errors import StataError, Unsupported
from ..interp import command, require_identified_coefficients
from ..syntax import _match, opt_lookup, parse_options, scan, split_top, unquote
from . import coefplot_matrix
from .twoway import _axis_scale, _text_arg

PLOT_LOOK = ("LABel() MSymbol() MColor() MFColor() MLColor() MSize() MLWidth() MStyle() MLABel() MLABColor() "
             "MLABSize() MLABPosition() MLABGap() MLABAngle() CIOPts() LColor() LWidth() LPattern() PSTyle() COLor() "
             "LEGend() NOKEY")
PLOT_DATA = "OFFset() NOCI"
OVERALL_LOOK = ("TItle() SUBtitle() XTItle() YTItle() XLAbel() YLAbel() XTICk() YTICk() XMTick() YMTick() XLIne() "
                "YLIne() SCHeme() GRAPHRegion() PLOTRegion() LEGend() NOTE() CAPtion() XSIZe() YSIZe() ASPECTratio() "
                "TEXT() NODraw B1Title() L1Title() T1Title() R1Title() COEFLabels() CIOPts() MSymbol() MColor() "
                "MFColor() MLColor() MSize() MLABel() MLABColor() MLABSize() MLABPosition() MLABGap() FORmat() GRid() "
                "NOLABel() LColor() LWidth() LPattern() PSTyle() COLor() HEADings() GRoups() XSCale() YSCale() "
                "BYOPts() NOKEY PLOTLabels()")
OVERALL_DATA = "KEEP() DROP() VERTical HORizontal LEVel() LEVELS() NOCI NOOFFsets NAME()"
FACTOR_LABEL = re.compile(r'(\d+\.[A-Za-z_]\w*)\s*=\s*"([^"]+)"\s*')
SPREAD = 0.6


def _tight(opts):
    """'keep ( a)' -> 'keep( a)': an option name may be followed by blanks before its parenthesis."""
    out, i, n = [], 0, len(opts)
    inq = {k for k, c, d, q in scan(opts) if q}
    while i < n:
        if opts[i].isspace() and i not in inq:
            j = i
            while j < n and opts[j].isspace():
                j += 1
            if j < n and opts[j] == "(" and out and re.match(r"[A-Za-z0-9_]", out[-1]) and _word_before(out):
                i = j
                continue
        out.append(opts[i])
        i += 1
    return "".join(out)


def _word_before(chars):
    """True when the text before is an option name at the top level (not inside another option's parentheses)."""
    s = "".join(chars)
    depth = 0
    for _, c, d, q in scan(s):
        if not q and c in "([":
            depth += 1
        elif not q and c in ")]":
            depth -= 1
    return depth == 0


def _segments(rest):
    """The text split at each top-level '||' (outside quotes and parentheses)."""
    s = rest.strip()
    cuts, skip = [], -1
    for k, c, d, q in scan(s):
        if k > skip and not q and d == 0 and c == "|" and s[k:k + 2] == "||":
            cuts.append(k)
            skip = k + 1
    out, start = [], 0
    for k in cuts:
        out.append(s[start:k])
        start = k + 2
    out.append(s[start:])
    return out


def _split(rest):
    """(plot texts, option text). A plot is '(name [, plot options])' or a bare name before the comma."""
    s = rest.strip()
    plots, i, n = [], 0, len(s)
    while i < n:
        while i < n and s[i].isspace():
            i += 1
        if i >= n:
            return plots, ""
        if s[i] == ",":
            return plots, s[i + 1:]
        if s[i] == "(":
            j = _match(s, i)
            plots.append(s[i + 1:j])
            i = j + 1
            continue
        m = re.match(r"[^\s,(]+", s[i:])
        plots.append(m.group(0))
        i += len(m.group(0))
    return plots, ""


def _classify(options, look, data, what):
    kept = {}
    for name, value in options.items():
        for kind, spec in (("look", look), ("data", data)):
            try:
                hit = opt_lookup({name: value}, spec)
            except StataError:
                continue
            canon, val = next(iter(hit.items()))
            if kind == "data" or canon in ("label", "title", "xtitle", "ytitle", "yline", "xline", "xscale",
                                           "yscale"):
                kept[canon] = val
            break
        else:
            raise Unsupported(f"coefplot {what} option {name}")
    return kept


def _patterns(text):
    pats = unquote(text).split()
    for p in pats:
        if ":" in p:
            raise Unsupported("coefplot keep()/drop() with an equation name")
    return pats


def _result(it, name):
    if name == ".":
        if not it.e:
            raise Unsupported("coefplot with no active estimation results")
        return it.e
    stored = getattr(it, "estimates", {})
    if name not in stored:
        raise Unsupported(f"coefplot: no stored estimates named {name}")
    return stored[name]


def _critical_value(e, level):
    df = e.get("df_r")
    p = 1 - (1 - level / 100) / 2
    if df is not None and np.isfinite(df) and 0 < df < 8e307:
        return SS.t.ppf(p, df)
    return SS.norm.ppf(p)


def _refs(text):
    """Numbers at the start of yline()/xline(); anything else there is look."""
    vals = []
    for tok in unquote(str(text)).split(",")[0].split():
        try:
            vals.append(float(tok))
        except ValueError:
            return []
    return vals


def _global(it, tail):
    """Global options: the classified option dict plus the level and the keep/drop patterns."""
    gopts = _classify(parse_options(_tight(tail)), OVERALL_LOOK, OVERALL_DATA, "")
    if "vertical" in gopts and "horizontal" in gopts:
        raise StataError("options vertical and horizontal may not be combined", 198)
    for ax in ("xscale", "yscale"):
        words = set(re.findall(r"[a-z]+", str(gopts.get(ax, "")).lower()))
        if words & {"log", "reverse", "reverse", "rev", "range", "r"}:
            raise Unsupported(f"coefplot {ax}()")
    if "levels" in gopts and "level" in gopts:
        raise Unsupported("coefplot level() with levels()")
    lev = gopts.get("levels", gopts.get("level"))
    if lev is None:
        level = float(str(it.settings.get("level", 95)))
    else:
        parts = unquote(str(lev)).split()
        if len(parts) != 1:
            raise Unsupported("coefplot with several confidence levels")
        level = float(parts[0])
    if not 10 <= level <= 99.99:
        raise StataError("level() must be between 10 and 99.99 inclusive", 198)
    keep = _patterns(gopts["keep"]) if "keep" in gopts else None
    drop = _patterns(gopts["drop"]) if "drop" in gopts else []
    return gopts, level, keep, drop


def _panel(it, texts, glob, title):
    """One panel (a twoway graph) of the plots in texts under the global options."""
    gopts, level, keep, drop = glob
    if not texts:
        texts = ["."]
    plots = []
    for i, text in enumerate(texts, 1):
        head, _, popt = text.partition(",")
        names = head.split()
        if len(names) != 1:
            raise Unsupported("coefplot plot with several models" if names else "coefplot empty plot")
        po = _classify(parse_options(_tight(popt)), PLOT_LOOK, PLOT_DATA, "plot")
        e = _result(it, names[0])
        if e.get("cmd") == "areg":
            raise Unsupported("coefplot after areg (no log shows it)")
        teffects = e.get("cmd") == "teffects"
        if keep is None and "drop" not in gopts and not teffects:
            raise Unsupported("coefplot without keep() or drop(): whether the constant is drawn")
        if "_eqnames" in e:
            raise Unsupported("coefplot on a multi-equation result")
        if teffects:
            e = e["_teffects_plot"]
        if "_colnames" not in e or "_b" not in e:  # e.g. a stored conjoint result: only e(results…) matrices
            raise Unsupported(f"coefplot of a {e.get('cmd', 'stored')} result that keeps no coefficient vector")
        cols = list(e["_colnames"])
        if any(col in e.get("_unpinned", ()) for col in cols):
            raise Unsupported("coefplot of a result holding coefficients that are not pinned")
        b = np.asarray(e["_b"], dtype=float).ravel()
        V = np.asarray(e["V"], dtype=float)
        q = _critical_value(e, level)
        rows = []
        for j, c in enumerate(cols):
            selector = c.removeprefix("o.") if e.get("_collinear") else c
            aliases = (c, selector)
            if keep is not None and not any(fnmatchcase(a, p) for a in aliases for p in keep):
                continue
            if any(fnmatchcase(a, p) for a in aliases for p in drop):
                continue
            require_identified_coefficients(e, (c,))
            v = float(V[j, j])
            if not v > 0:
                raise Unsupported(f"coefplot: coefficient {c} has no variance (omitted or base level)")
            se = float(np.sqrt(v))
            rows.append((c, float(b[j]), float(b[j]) - q * se, float(b[j]) + q * se))
        label = _text_arg(po["label"]) if "label" in po else names[0]
        offset = None
        if "offset" in po:
            try:
                offset = float(unquote(str(po["offset"])))
            except ValueError:
                raise StataError("offset() invalid", 198) from None
        plots.append({"label": label, "rows": rows, "offset": offset,
                      "noci": "noci" in po or "noci" in gopts})
    if not any(p["rows"] for p in plots):
        raise Unsupported("coefplot: no coefficients to plot")

    cats = []
    for p in plots:
        for r in p["rows"]:
            if r[0] not in cats:
                cats.append(r[0])
    vertical = "vertical" in gopts
    P, C = len(plots), len(cats)
    pos = {c: (k + 1 if vertical else C - k) for k, c in enumerate(cats)}
    specs = []
    for pi, p in enumerate(plots, 1):
        if p["offset"] is not None:
            off = p["offset"]
        elif "nooffsets" in gopts or P == 1:
            off = 0.0
        else:
            off = (pi - (P + 1) / 2) * SPREAD / P
        at = np.array([pos[r[0]] + off for r in p["rows"]])
        est = np.array([r[1] for r in p["rows"]])
        lo = np.array([r[2] for r in p["rows"]])
        hi = np.array([r[3] for r in p["rows"]])
        if not p["noci"]:
            specs.append({"type": "rcap", "x": at, "y1": lo, "y2": hi, "horizontal": not vertical,
                          "coefs": [r[0] for r in p["rows"]], "label": p["label"]})
        x, y = (at, est) if vertical else (est, at)
        specs.append({"type": "scatter", "series": [{"name": p["label"], "x": x, "y": y}],
                      "coefs": [r[0] for r in p["rows"]], "label": p["label"]})
    ticks = [(float(pos[c]), c) for c in cats]
    g = {"kind": "twoway", "plots": specs, "source": "coefplot", "level": level,
         "xscale": _axis_scale("", "x"), "yscale": _axis_scale("", "y"),
         "xlab": _text_arg(gopts["xtitle"]) if "xtitle" in gopts else "",
         "ylab": _text_arg(gopts["ytitle"]) if "ytitle" in gopts else "",
         "title": title,
         ("xticks" if vertical else "yticks"): ticks,
         "refs": [("y", v) for v in _refs(gopts.get("yline", ""))] + [("x", v) for v in _refs(gopts.get("xline", ""))]}
    return g


def _common_value_axis(panels, vertical):
    """Subgraph panels share the value axis: each gets the range of every panel's points, ends and lines."""
    vals = []
    for g in panels:
        for p in g["plots"]:
            if p["type"] == "rcap":
                vals += list(p["y1"]) + list(p["y2"])
            else:
                vals += [float(v) for v in p["series"][0]["y" if vertical else "x"]]
        vals += [v for ax, v in g["refs"] if ax == ("y" if vertical else "x")]
    rng = (float(min(vals)), float(max(vals)))
    for g in panels:
        g["yscale" if vertical else "xscale"]["range"] = rng


def _factor_rows(e, model, drop, level):
    references = e.get("_factor_references")
    if e.get("cmd") != "regress" or references is None:
        raise Unsupported(f"coefplot baselevels: {model} has no stored factor reference metadata")
    q = _critical_value(e, level)
    names = list(e["_colnames"])
    values = list(zip(e["_b"], np.diag(e["V"])))
    ref_positions = {position for position, _ in references}
    for position, name in references:
        names.insert(position, name)
        values.insert(position, (0.0, 0.0))
    rows = []
    for position, (name, (b, v)) in enumerate(zip(names, values)):
        if any(fnmatchcase(name, pattern) for pattern in drop):
            continue
        reference = position in ref_positions
        if not reference and not v > 0:
            raise Unsupported(f"coefplot: coefficient {name} has no variance (omitted or base level)")
        half_width = q * math.sqrt(v)
        rows.append((name, b, b - half_width, b + half_width, reference))
    return rows


def _factor_panels(it, segments, tail):
    """Lay out named regress results without rebuilding factor rows from live data."""
    matrix = coefplot_matrix
    opts = matrix._options(_tight(tail), "KEEP() DROP() OMITted BASELevels COEFLabels() HEADings() "
                          "XLIne() XLAbel() SUBtitle() SCAle() XTItle() BYOPts()")
    layout = matrix._options(opts.get("byopts", ""), "COMPact COLS()")
    columns = layout.get("cols", "2").strip()
    count = len(segments)
    legacy = count == 2 and columns == "2"
    if not legacy and (count < 2 or not {"compact", "cols"} <= layout.keys()
                       or not re.fullmatch(r"[1-9][0-9]*", columns)
                       or len(columns) > len(str(count)) or int(columns) > count):
        raise Unsupported("coefplot baselevels requires byopts(compact cols()) with at most one column per panel")
    if opts.get("keep", "").strip() != "*:" or not {"drop", "coeflabels", "headings"} <= opts.keys():
        raise Unsupported("coefplot baselevels requires keep(*:), drop(), coeflabels() and headings()")
    matrix._look_options({key: value for key, value in opts.items() if key != "byopts"})
    label_pairs = matrix._labels(opts["coeflabels"], FACTOR_LABEL, "coeflabels")
    labels = {key: matrix._plain_label(value) for key, value in label_pairs}
    heading_text, heading_style = split_top(opts["headings"])
    matrix._options(heading_style or "", "NOGap")
    heading_pairs = matrix._labels(heading_text, FACTOR_LABEL, "coeflabels")
    headings = {key.partition(".")[2]: matrix._plain_label(value) for key, value in heading_pairs}
    if (len(labels) != len(label_pairs) or len(headings) != len(heading_pairs)
            or any(key not in labels for key, _ in heading_pairs)):
        raise Unsupported("coefplot baselevels requires unique labels and one heading per named factor")

    drop = _patterns(opts["drop"])
    level = float(it.settings.get("level", 95))
    panels, limits = [], []
    for segment in segments:
        models, panel_tail = _split(segment)
        title = matrix._options(_tight(panel_tail), "BYLabel()").get("bylabel")
        if len(models) != 1 or title is None or not re.fullmatch(r"[A-Za-z_]\w*", models[0]):
            raise Unsupported("coefplot baselevels requires a named model and bylabel() per panel")
        model = models[0]
        rows = _factor_rows(_result(it, model), model, drop, level)
        if not rows:
            raise Unsupported(f"coefplot baselevels: {model} has no coefficients to plot")
        names, b, lo, hi, references = zip(*rows)
        groups = [name.partition(".")[2] for name in names]
        group_order = [group for group, _ in groupby(groups)]
        if (any(name not in labels for name in names) or any(group not in headings for group in groups)
                or len(group_order) != len(set(group_order))):
            raise Unsupported(f"coefplot baselevels: {model} requires a label for each drawn row and factor")
        panel, _, value_range = matrix.draw_panel(
            model, names, groups, np.array(b), np.array(lo), np.array(hi), labels,
            [headings[group] for group in group_order], opts, references=np.array(references))
        panel["panel_label"] = matrix._plain_label(title)
        if any(previous["reference_marker"] for previous in panels):
            panel["reference_marker"] = None
        panels.append(panel)
        limits.extend(value_range)
    return matrix.pack_panels(panels, limits, columns=None if legacy else int(columns))


def build(it, rest):
    """(graph, name). Without '||' one twoway panel; with '||' one panel per subgraph, laid out as a combine."""
    segs = _segments(rest)
    if len(segs) == 1:
        texts, tail = _split(segs[0])
        glob = _global(it, tail)
        gopts = glob[0]
        g = _panel(it, texts, glob, _text_arg(gopts["title"]) if "title" in gopts else "")
    else:
        last, gtail = _split(segs[-1])
        if last and gtail.strip():
            raise Unsupported("coefplot subgraphs: options after the last subgraph with no closing ||")
        subs = segs if last else segs[:-1]
        if not last and "baselevels" in parse_options(_tight(gtail)):
            return _factor_panels(it, subs, gtail), None
        glob = _global(it, gtail if not last else "")
        gopts = glob[0]
        panels = []
        for seg in subs:
            texts, stail = _split(seg)
            if not texts:
                raise Unsupported("coefplot empty subgraph")
            so = _classify(parse_options(_tight(stail)), PLOT_LOOK + " " + OVERALL_LOOK, "BYLabel()", "subgraph")
            panels.append(_panel(it, texts, glob, _text_arg(so["bylabel"]) if "bylabel" in so else ""))
        _common_value_axis(panels, "vertical" in gopts)
        n = len(panels)
        cols = math.ceil(math.sqrt(n))
        g = {"kind": "combine", "children": panels, "rows": -(-n // cols), "cols": cols, "colfirst": False,
             "title": _text_arg(gopts["title"]) if "title" in gopts else "", "source": "coefplot"}
    return g, (_text_arg(gopts["name"]) if "name" in gopts else None)


@command("coefplot", 8)
def cmd_coefplot(it, rest):
    from .graph import _layout
    notes = ()
    if re.match(r"\s*matrix\s*\(", rest, re.I):
        segments = _segments(rest)
        if len(segments) > 2:
            g, notes = coefplot_matrix.build_panels(it, segments)
        else:
            g, notes = coefplot_matrix.build(it, rest)
        name = None
    else:
        g, name = build(it, rest)
    _layout(g)
    graphs = it.__dict__.setdefault("graphs", {})
    key = name.split(",")[0].strip() if name else "Graph"
    graphs[key] = g
    it.graph = g
    for note in notes:
        it.print(note)
