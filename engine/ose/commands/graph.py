"""histogram and graph export (PDF, SVG, EPS, PNG); twoway plots live in twoway.py.

Graphs are drawn by our own minimal renderer. The numbers (bins, start,
width, heights) follow the language's documented rules; the picture's look
is ours and is not meant to reproduce any other program's styling.
"""
import hashlib
import json
import math
import ntpath
import os
import re
import stat
from copy import deepcopy
from dataclasses import dataclass, replace
from pathlib import Path
from xml.etree import ElementTree
from xml.sax.saxutils import escape, quoteattr

import numpy as np

from .. import missing as M
from ..errors import StataError, Unsupported
from ..fmt import gnum
from ..interp import command
from ..syntax import opt_lookup, parse_options, parse_standard, scan, split_top, unquote
from . import figure
from .core import _AmbiguousPath, _relative_path_of, author_path_parts, path_of, write_output
from .data import row_mask
from .fmtconfirm import require_default_format

# Styling options that change only the look of a graph. They are accepted
# and ignored by the renderer; everything else must be understood or fail.
STYLE = ("scheme() title() subtitle() xtitle() ytitle() xlabel() ylabel() xscale() yscale() xtick() ytick() "
         "graphregion() plotregion() legend() note() caption() name() saving() color() fcolor() lcolor() "
         "lwidth() lpattern() barwidth() gap() fintensity() bcolor() blcolor() blwidth() xsize() ysize() "
         "aspectratio() normopts() kdenopts() xline() yline() text() nodraw addlabels addlabopts() xmtick() "
         "ymtick() yaxis() xaxis() horizontal")


@dataclass(frozen=True)
class DrawingStyle:
    background: str | None = None
    plot_fill: str | None = None
    plot_frame: str | None = None
    y_grid: bool = False
    grid: tuple[str, float] = ("#a8afb8", 0.5)
    major_grid: tuple[str, float] = ("#a8afb8", 0.5)
    minor_grid: tuple[str, float] = ("#a8afb8", 0.5)
    heading: str = figure.BLACK
    text_box: str | None = None
    by_label_outline: str | None = None
    matrix_label_box: str | None = None


DEFAULT_STYLE = DrawingStyle()
SCHEMES = {"s2color": replace(DEFAULT_STYLE, y_grid=True)}
PLAIN_GRID = ("#d8d8d8", 0.45)


def drawing_style(it):
    if hasattr(it, "grstyle"):
        return it.grstyle
    return SCHEMES.get(it.settings.get("scheme"), DEFAULT_STYLE)


@command("grstyle")
def cmd_grstyle(it, rest):
    words = rest.split()
    if words == ["init"]:
        it.grstyle = SCHEMES.get(it.settings.get("scheme"), DEFAULT_STYLE)
    elif words == ["set", "plain"] and hasattr(it, "grstyle"):
        it.grstyle = replace(it.grstyle, background="#ffffff", plot_fill=None, plot_frame=None,
                            grid=PLAIN_GRID, major_grid=PLAIN_GRID, minor_grid=PLAIN_GRID,
                            heading=figure.BLACK, text_box=None, by_label_outline=None, matrix_label_box=None)
    else:
        raise Unsupported(f"grstyle {rest}".rstrip())


def _graph_set(it, arg):
    if arg.split() == ["ps", "logo", "off"]:
        # Our renderer does not add a vendor logo to its output.
        return
    match = re.fullmatch(r'window\s+fontface\s+"([^"\x00-\x1f\x7f]+)"', arg)
    if match is None or not match[1].strip():
        raise Unsupported(f"graph set {arg}".rstrip())
    it.graph_fontface = match[1].strip()


def label_grid(option, default=False):
    """Read the grid toggle from the options after the label list."""
    if not isinstance(option, str):
        return default
    _, flags = split_top(option)
    try:
        options = parse_options(flags or "")
    except StataError:
        return default  # Unrecognized label styling was already ignored.
    for key, value in options.items():
        if key.lower() in ("grid", "nogrid") and value is True:
            default = key.lower() == "grid"
    return default


def _hist_spec(it, rest):
    p = parse_standard(rest, using=False)
    o = opt_lookup(p.options, "BIN() Width() START() Discrete DENsity FRACtion FREQuency PERCent NORMal "
                              "KDENsity by() " + STYLE)
    if "by" in o or "discrete" in o or "kdensity" in o:
        raise Unsupported("histogram option " + next(k for k in ("by", "discrete", "kdensity") if k in o))
    if p.weight:
        raise Unsupported("histogram with weights")
    names = p.varlist.split()
    if len(names) != 1:
        raise StataError("too many variables specified", 103)
    v = it.ds.find(names[0])
    if v.isstr:
        raise StataError("type mismatch", 109)
    require_default_format(v, "histogram")
    x = v.data[row_mask(it, p)]
    x = x[x < M.SYSMISS]
    N = len(x)
    if N == 0:
        raise StataError("no observations", 2000)
    lo, hi = float(x.min()), float(x.max())
    start = float(o["start"]) if "start" in o else lo
    if start > lo:
        raise StataError("start() must be less than or equal to the minimum", 198)
    if "bin" in o and "width" in o:
        raise StataError("options bin() and width() may not be combined", 198)
    if "width" in o:
        width = float(o["width"])
        k = max(int(math.ceil((hi - start) / width)), 1)
    else:
        k = int(o["bin"]) if "bin" in o else int(min(math.sqrt(N), 10 * math.log10(N)))
        k = max(k, 1)
        width = (hi - start) / k if hi > start else 1.0
    edges = start + width * np.arange(k + 1)
    idx = np.clip(np.floor((x - start) / width).astype(int), 0, k - 1)
    counts = np.bincount(idx, minlength=k).astype(float)
    if "frequency" in o:
        heights, ylab = counts, "Frequency"
    elif "fraction" in o:
        heights, ylab = counts / N, "Fraction"
    elif "percent" in o:
        heights, ylab = 100 * counts / N, "Percent"
    else:
        heights, ylab = counts / (N * width), "Density"
    style = drawing_style(it)
    spec = {"kind": "hist", "edges": edges, "heights": heights, "ylab": ylab, "drawing_style": style,
            "x_grid": label_grid(o.get("xlabel")), "y_grid": label_grid(o.get("ylabel"), style.y_grid),
            "xlab": unquote(o["xtitle"]) if isinstance(o.get("xtitle"), str) else (v.label or v.name),
            "title": unquote(o["title"]) if isinstance(o.get("title"), str) else "",
            "name": unquote(o["name"]).split(",")[0].strip() if isinstance(o.get("name"), str) else None}
    if "normal" in o:
        mu, sd = float(np.mean(x)), float(np.std(x, ddof=1))
        xs = np.linspace(edges[0], edges[-1], 200)
        dens = np.exp(-0.5 * ((xs - mu) / sd) ** 2) / (sd * math.sqrt(2 * math.pi))
        scale = {"Density": 1.0, "Frequency": N * width, "Fraction": width, "Percent": 100 * width}[ylab]
        spec["curve"] = (xs, dens * scale)
    return spec, k, start, width


@command("histogram", 4)
def cmd_histogram(it, rest):
    spec, k, start, width = _hist_spec(it, rest)
    it.graph = spec
    name = spec.pop("name", None)
    it.__dict__.setdefault("graphs", {})[name or "Graph"] = spec
    it.print(f"(bin={k}, start={gnum(start, 9)}, width={gnum(width, 9)})")


@command("graph", 2)
def cmd_graph(it, rest):
    w = rest.split(None, 1)
    sub = w[0] if w else ""
    arg = w[1] if len(w) > 1 else ""
    if sub == "export":
        return _export(it, arg)
    if sub == "save":
        return _save(it, arg)
    if sub == "set":
        return _graph_set(it, arg)
    if sub == "close":
        return
    if sub == "drop":
        return _drop(it, arg)
    if sub == "copy":
        return _copy(it, arg)
    if sub == "combine":
        return _combine(it, arg)
    if sub == "box":
        from .graph_box import build
        spec = build(it, arg)
        _store(it)["Graph"] = spec
        it.graph = spec
        return
    if len(sub) >= 2 and "twoway".startswith(sub.lower()):
        return draw_twoway(it, arg)
    if sub.lower() in ("bar", "hbar", "dot"):
        from .graph_cat import draw
        return draw(it, sub.lower(), arg)
    raise Unsupported(f"graph {sub}")


@command("gr_edit")
def cmd_gr_edit(it, rest):
    """Apply the two witnessed edits to the current matrix coefficient plot."""
    small = re.fullmatch(r"\.b2title\.style\.editstyle\s+size\(small\)\s+editcopy", rest)
    append = re.fullmatch(r"\.b2title\.text\.Arrpush\s+([ -~]+)", rest)
    if not small and (not append or "{" in append[1] or "}" in append[1]):
        raise Unsupported("gr_edit form outside plain b2title text and size(small)")
    g = getattr(it, "graph", None)
    if not g or not (g.get("kind") == "matrix_panels" or
                     (g.get("source") == "coefplot" and g.get("category_headings"))):
        raise Unsupported("gr_edit requires a current matrix coefficient plot")
    if small:
        g["b2title_size"] = 7
    else:
        g.setdefault("b2title_lines", []).append(append[1])


def draw_twoway(it, rest, *, plot=None):
    """Store the normal twoway spec with its session style and the label grid toggles."""
    from . import twoway

    if plot is not None:
        rest = f"{plot} {rest}"
    twoway.draw(it, rest)
    style = drawing_style(it)
    it.graph.update(drawing_style=style, **_twoway_grids(twoway.split_plots(rest), style))


def _twoway_grids(parts, style):
    # The twoway builder already validated the option lists. Read only the label
    # switches here, in the same order it merges overall options.
    plots, trailing = parts
    flags = {"x_grid": False, "y_grid": style.y_grid}
    for text in (trailing, *plots):
        _, options = split_top(text)
        for name, value in parse_options(options or "").items():
            name = name.lower()
            if len(name) >= 3 and any(label.startswith(name) for label in ("xlabel", "ylabel")):
                key = f"{name[0]}_grid"
                flags[key] = label_grid(value, style.y_grid if key == "y_grid" else False)
    return flags


EXPORT_KINDS = ("pdf", "svg", "eps", "png", "tif")
FORMAT_WORD = {"tif": "TIFF"}
GPH_HEADER = b"<!-- Open Stats Engine graph document; not a vendor .gph file -->\n"
SVG_NS = "{http://www.w3.org/2000/svg}"
GPH_BYTE_LIMIT = 2 * 1024 * 1024
GPH_DRAW_LIMIT = 25_000
GPH_PANEL_LIMIT = 256
GPH_DEPTH_LIMIT = 12
SAVED_GRAPH_STATES = {"vioplot": "ose-vioplot-1", "catplot": "ose-catplot-1"}
MAX_COMBINED_CANVAS_PT = 1008
INVALID_XML_TEXT = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff\ufffe\uffff]")


def _graph_output_path(it, fname):
    path = path_of(it, fname)
    parent, filename = os.path.split(path)
    if os.path.isdir(parent) or author_path_parts(unquote(fname)):
        return path
    # Allow a relative output to spell a local directory with different case.
    # Absolute author paths have already been resolved and checked by path_of.
    cwd = os.path.realpath(it.cwd)
    try:
        resolved = _relative_path_of(cwd, ntpath.dirname(fname).replace("\\", "/"), read=True, within=cwd)
    except _AmbiguousPath:
        raise StataError(f"ose: ambiguous graph output directory: {fname}", 603) from None
    if resolved is None:
        raise StataError(f"file {fname} could not be opened", 603)
    return os.path.join(resolved, filename)


def _save(it, arg):
    target, options = split_top(arg)
    opts = parse_options(options or "")
    if opts and opts != {"replace": True}:
        raise Unsupported("graph save options other than replace")
    target = target.strip()
    if not target or any(c.isspace() and not quoted for _, c, _, quoted in scan(target)):
        raise Unsupported("graph save requires a single filename")
    fname = unquote(target)
    ext = ntpath.splitext(fname)[1]
    if not fname or (ext and ext.lower() != ".gph"):
        raise Unsupported("graph save requires a .gph filename")
    if not ext:
        fname += ".gph"

    graph = _graph_named(it, None)
    path = _graph_output_path(it, fname)
    replace = "replace" in opts
    existed = os.path.lexists(path)
    if existed and not replace:
        raise StataError(f"file {fname} already exists", 602)
    width, height = _canvas_size(graph)
    svg = _svg(_layout(graph, default_style=drawing_style(it)), height, width, getattr(it, "graph_fontface", None))
    state_id = SAVED_GRAPH_STATES.get(graph["kind"])
    if state_id:
        # Keep a viewable SVG and the data needed to redraw the panel.
        payload = escape(json.dumps(graph, ensure_ascii=False, allow_nan=False))
        state = f'<metadata id="{state_id}">{payload}</metadata>\n'.encode()
        svg = svg.removesuffix(b"</svg>") + state + b"</svg>"
    try:
        write_output(path, GPH_HEADER + svg, replace=replace)
    except FileExistsError:
        raise StataError(f"file {fname} already exists", 602) from None
    except OSError:
        raise StataError(f"file {fname} could not be opened", 603) from None
    if len(svg) + len(GPH_HEADER) <= GPH_BYTE_LIMIT:
        it.__dict__.setdefault("_saved_graphs", {})[os.path.realpath(path)] = hashlib.sha256(svg).digest()
    # Newer open-log form: EX9SDT log 10871674, lines 46–56.
    if replace and not existed:
        it.print(f"(file {fname} not found)")
    it.print(f"file {fname} saved")


def _export(it, arg):
    p = parse_standard(arg, using=False)
    o = opt_lookup(p.options, "as() replace name() width() height() fontface() mag() cmyk() preview() quality() "
                              "orientation() logo() translator() tmargin() lmargin() rmargin() bmargin() fontfacesans() "
                              "fontfaceserif() fontfacemono() fontfacesymbol()")
    fname = unquote(p.varlist.strip())
    suffix = ntpath.splitext(fname)[1]
    kind = (o.get("as") or suffix.lstrip(".")).lower()
    if not suffix:
        fname += "." + kind
    if kind not in EXPORT_KINDS:
        raise Unsupported(f"graph export as {kind}")
    if "preview" in o and kind != "eps":
        raise StataError("option preview() not allowed", 198)
    g = _graph_named(it, o.get("name"))
    path = _graph_output_path(it, fname)
    exists = os.path.exists(path)
    if exists and "replace" not in o:
        raise StataError(f"file {fname} already exists", 602)
    if not os.path.isdir(os.path.dirname(os.path.abspath(path))):
        raise StataError(f"file {fname} could not be opened", 603)
    shapes = _layout(g, default_style=drawing_style(it))
    width, height = _canvas_size(g)
    face = getattr(it, "graph_fontface", None)
    data = {"pdf": lambda: _pdf(shapes, height, width), "svg": lambda: _svg(shapes, height, width, face),
            "eps": lambda: figure.eps(shapes, width, height), "png": lambda: _raster(shapes, width, height, face).png(),
            "tif": lambda: _raster(shapes, width, height, face).tif()}[kind]()
    if not exists and "replace" in o:
        # Witnessed: EX9SDT (EPS) prints this note before the saved line when replace names a file that is not
        # there yet; QVBAZH prints it for a new PNG name and omits it for the same call on an existing one.
        it.print(f"(file {fname} not found)")
    # Write beside the target and rename over it: an existing file (read-only, or a hard link into a shared cache)
    # is replaced, never rewritten in place.
    tmp = f"{path}.ose-{os.getpid()}.tmp"
    try:
        with open(tmp, "wb") as f:
            f.write(data)
        os.replace(tmp, path)
    except OSError:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise StataError(f"file {fname} could not be opened", 603) from None
    on_graph_export = getattr(it, "on_graph_export", None)
    if on_graph_export is not None:
        on_graph_export(path, kind)
    # The format word is the kind in capitals, except TIFF: census 11-27, all 53 tif write notes in both wordings say
    # TIFF (open witness YVFD9A Covidrisk_appendix log, FigureE1.tif).
    it.print(f"file {fname} saved as {FORMAT_WORD.get(kind, kind.upper())} format")


def _store(it):
    return it.__dict__.setdefault("graphs", {})


def _drop(it, arg):
    """Forget named graphs. A name we never stored (a graph kind we draw without keeping its name) is passed over
    silently, as before: the authors' log shows the call succeeded, so the name existed in their session."""
    p = parse_standard(arg, using=False)
    if p.options:
        raise Unsupported("graph drop with options")
    graphs = _store(it)
    names = p.varlist.split()
    if names == ["_all"]:
        graphs.clear()
        it.graph = None
        return
    for n in names:
        g = graphs.pop(n, None)
        if g is not None and n == "Graph" and getattr(it, "graph", None) is g:
            it.graph = None


def _copy(it, arg):
    """graph copy [oldname] newname [, replace]: keep a graph under another name. Prints nothing."""
    p = parse_standard(arg, using=False)
    o = opt_lookup(p.options, "replace")
    names = p.varlist.split()
    if len(names) not in (1, 2):
        raise StataError("invalid syntax", 198)
    try:
        src = _graph_named(it, names[0] if len(names) == 2 else None)
    except StataError as e:   # no current graph, or no such name: the author's error text is unwitnessed
        raise Unsupported(f"graph copy with no graph to copy ({e})") from None
    new = names[-1]
    graphs = _store(it)
    if new in graphs and "replace" not in o:
        raise Unsupported(f"graph copy onto existing name {new} without replace")
    graphs[new] = deepcopy(src)   # a snapshot: later changes to the source graph must not reach the copy


COMBINE_LOOK = ("TItle() SUBtitle() NOTE() CAPtion() GRAPHRegion() PLOTRegion() IMargin() ISCale() ALTSHrink "
                "NOCOPies XSIZe() YSIZe() SCHeme() COMMONScheme NODraw L1Title() B1Title() T1Title() R1Title() "
                "L2Title() B2Title() T2Title() R2Title() FXSIZe() FYSIZe() MARGins()")
COMBINE_DATA = "ROWs() COLs() COLFirst NAME() xcommon ycommon"


def _combine_names(arg):
    start = 0
    for i, char, depth, quoted in scan(arg):
        if char.isspace() and depth == 0 and not quoted:
            if start < i:
                yield arg[start:i]
            start = i + 1
    if start < len(arg):
        yield arg[start:]


def _saved_basename(name, command):
    if not name or re.search(r'[/\\:*?"\x00-\x1f]', name) or ".." in name or name == ".":
        raise Unsupported(f"{command} requires local saved graph filenames")
    ext = ntpath.splitext(name)[1]
    if ext and ext.lower() != ".gph":
        raise Unsupported(f"{command} requires .gph filenames")
    return name if ext else name + ".gph"


def _finite(number):
    value = float(number)
    # Allow room for off-canvas annotations while keeping raster arithmetic finite.
    if not -1e9 <= value <= 1e9:
        raise ValueError("saved graph coordinate outside the drawing range")
    return value


def _svg_color(text):
    if not re.fullmatch(r"#[0-9a-fA-F]{6}", text):
        raise ValueError("invalid graph color")
    return text


def _valid_xml_text(text):
    return isinstance(text, str) and not INVALID_XML_TEXT.search(text)


def _drawing_cost(shapes):
    work = len(shapes)
    for shape in shapes:
        if shape[0] in ("poly", "fill"):
            work += len(shape[1])
        elif shape[0] in ("text", "vtext"):
            work += len(shape[3])
        if work > GPH_DRAW_LIMIT:
            raise Unsupported("graph combine saved drawing is too large")
    return work


def _validate_drawing(shapes):
    for shape in shapes:
        kind = shape[0]
        if kind in ("poly", "fill"):
            coordinates = (coordinate for point in shape[1] for coordinate in point)
        else:
            coordinates = shape[1:5] if kind in ("rect", "line") else shape[1:3]
        width = shape[3] if kind == "poly" else shape[6] if kind == "line" else None
        if any(not -1e9 <= value <= 1e9 for value in coordinates) or (
                width is not None and not 0 <= width <= 1e9):
            raise Unsupported("graph combine coordinate outside the drawing range")


@dataclass
class _LayoutBudget:
    panels: int
    drawing: int

    def enter(self, depth):
        self.panels -= 1
        if self.panels < 0 or depth > GPH_DEPTH_LIMIT:
            raise Unsupported("graph combine saved panel layout is too large")

    def charge(self, shapes):
        self.drawing -= _drawing_cost(shapes)
        if self.drawing < 0:
            raise Unsupported("graph combine saved drawing is too large")


def _nonnegative(text):
    value = _finite(text)
    if value < 0:
        raise ValueError("negative saved graph extent")
    return value


def _saved_shapes(root, state, height):
    """Read only the static primitives that our older SVG saves wrote."""
    shapes = []
    for element in root:
        if (element.tail or "").strip():
            raise ValueError("unexpected saved graph text")
        if element is state:
            continue
        tag = element.tag.removeprefix(SVG_NS)
        attrs = element.attrib
        if not element.tag.startswith(SVG_NS) or len(element) or (tag != "text" and (element.text or "").strip()):
            raise ValueError("unexpected subelement in a saved graph")

        def xy(x, y):
            return _finite(attrs[x]), height - _finite(attrs[y])

        if tag == "rect":
            x, top = xy("x", "y")
            w, h = _nonnegative(attrs["width"]), _nonnegative(attrs["height"])
            _nonnegative(attrs["stroke-width"])
            shapes.append(("rect", x, top - h, w, h, _svg_color(attrs["fill"]), None))
        elif tag in ("polyline", "polygon"):
            points = []
            for pair in attrs["points"].split():
                x, y = map(_finite, pair.split(","))
                points.append((x, height - y))
            if not points:
                raise ValueError("empty saved polygon")
            if tag == "polygon":
                shapes.append(("fill", points, _svg_color(attrs["fill"]), None))
            else:
                shapes.append(("poly", points, _svg_color(attrs["stroke"]), _nonnegative(attrs["stroke-width"]), None))
        elif tag == "line":
            shapes.append(("line", *xy("x1", "y1"), *xy("x2", "y2"), _svg_color(attrs["stroke"]),
                           _nonnegative(attrs["stroke-width"]), None))
        elif tag == "circle":
            radius = _nonnegative(attrs["r"])
            if not 0 < radius <= MAX_COMBINED_CANVAS_PT:
                raise ValueError("invalid saved graph radius")
            shape = ("dot", *xy("cx", "cy"), _svg_color(attrs["fill"]), None)
            shapes.append(shape if radius == figure.DOT_RADIUS else shape + (radius,))
        elif tag == "text":
            if "transform" in attrs:
                match = re.fullmatch(r"translate\(([^,]+),([^)]+)\) rotate\(-90\)", attrs["transform"])
                if not match:
                    raise ValueError("unexpected transform in a saved graph")
                x, y = map(_finite, match.groups())
                shape = ("vtext", x, height - y, element.text or "")
            else:
                anchor = {"start": "l", "middle": "c", "end": "r"}[attrs["text-anchor"]]
                shape = ("text", *xy("x", "y"), element.text or "", anchor)
            if "font-size" in attrs or "fill" in attrs or "font-weight" in attrs:
                size = _finite(attrs.get("font-size", 8))
                if not 0 < size <= MAX_COMBINED_CANVAS_PT:
                    raise ValueError("invalid saved graph font size")
                shape += (size,)
                if "fill" in attrs or "font-weight" in attrs:
                    shape += (_svg_color(attrs["fill"]) if "fill" in attrs else None,)
                if "font-weight" in attrs:
                    if attrs["font-weight"] != "bold" or shape[0] == "vtext":
                        raise ValueError("unexpected saved graph font weight")
                    shape += (True,)
            shapes.append(shape)
        else:
            raise ValueError("unknown saved graph primitive")
    _drawing_cost(shapes)
    return shapes


def _read_gph(it, name, bytes_left, *, local=False, current_session=False):
    path = path_of(it, name, read=True)

    def open_regular(path, flags):
        if local:
            flags |= getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(path, flags | getattr(os, "O_NONBLOCK", 0))
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise Unsupported(f"graph combine needs a regular saved graph file: {name}")
        except BaseException:
            os.close(fd)
            raise
        return fd

    try:
        with open(path, "rb", opener=open_regular) as stream:
            bytes_left -= len(GPH_HEADER)
            if bytes_left < 0:
                raise Unsupported("graph combine saved files exceed the byte limit")
            if stream.read(len(GPH_HEADER)) != GPH_HEADER:
                raise Unsupported(f"graph combine needs a file written by graph save: {name}")
            svg = stream.read(bytes_left + 1)
            if len(svg) > bytes_left:
                raise Unsupported("graph combine saved files exceed the byte limit")
    except FileNotFoundError:
        raise StataError(f"file {name} not found", 601) from None
    except OSError:
        raise StataError(f"file {name} could not be opened", 603) from None
    if current_session:
        expected = getattr(it, "_saved_graphs", {}).get(os.path.realpath(path))
        if expected != hashlib.sha256(svg).digest():
            raise Unsupported(f"grc1leg2 requires a graph saved earlier in this run: {name}")
    try:
        if not svg.startswith(b"<svg ") or b"<!" in svg:
            raise ValueError("unexpected saved graph markup")
        root = ElementTree.fromstring(svg)
        if root.tag != SVG_NS + "svg" or (root.text or "").strip():
            raise ValueError("unexpected saved graph canvas")
        dimensions = (root.get("width", ""), root.get("height", ""))
        if any(not re.fullmatch(r"[1-9][0-9]{0,3}", value) for value in dimensions):
            raise ValueError("invalid saved graph dimensions")
        canvas = tuple(map(int, dimensions))
        if max(canvas) > MAX_COMBINED_CANVAS_PT:
            raise ValueError("saved graph dimensions are too large")
        metadata = root.findall(SVG_NS + "metadata")
        if len(metadata) > 1 or len(root) > GPH_DRAW_LIMIT:
            raise ValueError("unexpected saved graph elements")
        state = metadata[0] if metadata else None
        shapes = _saved_shapes(root, state, canvas[1])
        if state is not None:
            if len(state) or canvas != (W_PT, H_PT):
                raise ValueError("unknown saved graph state")
            if state.get("id") == SAVED_GRAPH_STATES["vioplot"]:
                from .vioplot import read_state
            elif state.get("id") == SAVED_GRAPH_STATES["catplot"]:
                from .catplot import read_state
            else:
                raise ValueError("unknown saved graph state")
            return read_state(json.loads(state.text or "")), len(svg) + len(GPH_HEADER)
        return {"kind": "saved", "shapes": shapes, "canvas": canvas}, len(svg) + len(GPH_HEADER)
    except (ElementTree.ParseError, TypeError, KeyError, ValueError, OverflowError, RecursionError):
        raise Unsupported(f"graph combine could not read saved graph {name}") from None


def _combine(it, arg):
    """Lay out named or engine-saved graphs in argument order."""
    p = parse_standard(arg, using=False)
    o = {}
    for k, v in p.options.items():
        for spec, keep in ((COMBINE_LOOK, False), (COMBINE_DATA, True)):
            try:
                hit = opt_lookup({k: v}, spec)
            except StataError:
                continue
            canon = next(iter(hit))
            if keep or canon in ("title", "imargin"):
                o[canon] = hit[canon]
            break
        else:
            raise Unsupported(f"graph combine option {k}")
    graphs = getattr(it, "graphs", {})
    sources = []
    for token in _combine_names(p.varlist):
        name = unquote(token)
        ext = ntpath.splitext(name)[1].lower()
        if token != name and not (ext == ".gph" and re.search(r'[/\\]', name)):
            sources.append((_saved_basename(name, "graph combine"), "local"))
        elif ext == ".gph" and (token != name or name not in graphs):
            # Keep the established explicit .gph form for relative subdirectories.
            if author_path_parts(name) or ntpath.splitdrive(name)[0] or ".." in name:
                raise Unsupported("graph combine requires relative saved graph filenames")
            sources.append((name, "saved"))
        else:
            sources.append((name, "memory"))
    kids, bounded = _combine_children(it, sources)
    common_x, common_y = "xcommon" in o, "ycommon" in o
    if common_x or common_y:
        from .vioplot import ranges
        if any(o.get(k) is not True for k in ("xcommon", "ycommon") if k in o):
            raise Unsupported("graph combine common axes do not take arguments")
        if any(kid["kind"] != "vioplot" for kid in kids):
            raise Unsupported("graph combine xcommon/ycommon require violin plots")
        x_ranges, y_ranges = zip(*(ranges(kid) for kid in kids))
        xlim = (min(lo for lo, _ in x_ranges), max(hi for _, hi in x_ranges)) if common_x else None
        ylim = (min(lo for lo, _ in y_ranges), max(hi for _, hi in y_ranges)) if common_y else None
        if ylim and not math.isfinite(ylim[1] - ylim[0]):
            raise Unsupported("graph combine common y range outside the numeric range")
    else:
        xlim = ylim = None
    title = unquote(str(o["title"]).split(",")[0]) if "title" in o else ""
    if bounded and not _valid_xml_text(title):
        raise Unsupported("graph combine title contains invalid text")
    rows, cols = _combine_grid(len(kids), o.get("rows"), o.get("cols"))
    g = {"kind": "combine", "children": kids, "rows": rows, "cols": cols, "colfirst": "colfirst" in o,
         "title": title, "xlim": xlim, "ylim": ylim, "no_inner_margin": str(o.get("imargin", "")).split() == ["0", "0"],
         "bounded": bounded}
    name = unquote(str(o["name"]).split(",")[0]).strip() if "name" in o else "Graph"
    _publish_combine(it, g, name)


def _combine_children(it, sources, *, current_session=False):
    if not sources:
        raise StataError("invalid syntax", 198)
    graphs = getattr(it, "graphs", {})
    bounded = any(mode != "memory" or graphs.get(name, {}).get("bounded") for name, mode in sources)
    if bounded and len(sources) >= GPH_PANEL_LIMIT:
        raise Unsupported("graph combine saved panel layout is too large")
    kids = []
    bytes_left = GPH_BYTE_LIMIT
    for name, mode in sources:
        if mode != "memory":
            kid, size = _read_gph(it, name, bytes_left, local=mode == "local", current_session=current_session)
            bytes_left -= size
        elif name in graphs:
            kid = graphs[name]
        else:
            raise Unsupported(f"graph combine of {name}, which is not a graph in memory")
        kids.append(kid)
    return kids, bounded


def _combine_grid(n, rows=None, cols=None):
    if rows is not None and cols is not None:
        raise StataError("options rows() and cols() may not be combined", 198)
    if rows is not None:
        rows = int(float(unquote(str(rows))))
        if rows < 1:
            raise StataError("invalid rows()", 198)
        return rows, -(-n // rows)
    cols = math.ceil(math.sqrt(n)) if cols is None else int(float(unquote(str(cols))))
    if cols < 1:
        raise StataError("invalid cols()", 198)
    return -(-n // cols), cols


def _publish_combine(it, g, name="Graph"):
    # A combined graph keeps the session drawing style it was made under.
    g.setdefault("drawing_style", drawing_style(it))
    if g["bounded"]:
        shapes = _layout(g)
        _validate_drawing(shapes)
        figure.check_raster_work(shapes, *_canvas_size(g))
    _store(it)[name] = it.graph = g


def _scale(shape, ox, oy, kx, ky):
    """Move one child shape into its cell."""
    t = shape[0]
    P = lambda x, y: (ox + x * kx, oy + y * ky)
    if t == "dot":
        return ("dot", *P(shape[1], shape[2]), *shape[3:])
    if t in ("poly", "fill"):
        return (t, [P(x, y) for x, y in shape[1]], *shape[2:])
    if t == "line":
        return ("line", *P(shape[1], shape[2]), *P(shape[3], shape[4]), *shape[5:])
    if t == "ring":
        return ("ring", *P(shape[1], shape[2]), shape[3] * min(kx, ky), *shape[4:])
    if t == "rect":
        return ("rect", *P(shape[1], shape[2]), shape[3] * kx, shape[4] * ky, *shape[5:])
    if t == "text" and len(shape) > 5:
        # Size (index 5, None for the default) scales with the cell; colour (index 6) is kept.
        size = None if shape[5] is None else shape[5] * min(kx, ky)
        return (t, *P(shape[1], shape[2]), *shape[3:5], size, *shape[6:])
    if t == "vtext" and len(shape) > 4:
        return (t, *P(shape[1], shape[2]), shape[3], shape[4] * min(kx, ky), *shape[5:])
    if t in ("text", "vtext"):
        return (t, *P(shape[1], shape[2]), *shape[3:])
    raise Unsupported(f"graph combine of a {t} shape")


def _combine_layout(g, budget, depth, style):
    width, height = _canvas_size(g)
    top = 20.0 if g["title"] else 0.0
    rows, cols = g["rows"], g["cols"]
    footer, bottom = g.get("footer", ((), 0.0))
    shapes = _background(style, width, height) + list(footer)
    if budget and shapes:
        budget.charge(shapes)
    has_shared_legend = "legend" in g
    if has_shared_legend:
        from .catplot import legend_layout
        legend, bottom = legend_layout(g["legend"], width, labsize=g.get("legend_labsize"))
        if bottom >= height - top:
            raise Unsupported("grc1leg2 legend leaves no room for the panels")
        if budget:
            budget.charge(legend)
        shapes.extend(legend)
    cw, ch = width / cols, (height - top - bottom) / rows
    if g["title"]:
        title = _heading(g["title"], style, width, height)
        if budget:
            budget.charge([title])
    for i, kid in enumerate(g["children"]):
        r, c = (i % rows, i // rows) if g["colfirst"] else (i // cols, i % cols)
        kid_width, kid_height = _canvas_size(kid)
        k = min(cw / kid_width, ch / kid_height)
        kx, ky = (cw / kid_width, ch / kid_height) if g.get("no_inner_margin") else (k, k)
        ox = c * cw + (cw - kid_width * kx) / 2
        oy = bottom + (rows - 1 - r) * ch + (ch - kid_height * ky) / 2
        panel = _layout(kid, g.get("xlim"), g.get("ylim"), budget=budget, depth=depth + 1,
                        show_legend=not has_shared_legend, default_style=style)
        shapes.extend(_scale(s, ox, oy, kx, ky) for s in panel)
    if g["title"]:
        shapes.append(title)
    return shapes


def _graph_named(it, name):
    """The graph an export refers to: the current one, or the one stored under name()."""
    graphs = getattr(it, "graphs", {})
    if name is not None:
        key = unquote(str(name)).strip()
        if key in graphs:
            return graphs[key]
        if key == "Graph" and getattr(it, "graph", None) is not None:
            return it.graph
        raise StataError(f"graph {key} not found", 111)
    g = getattr(it, "graph", None)
    if g is None:
        raise StataError("no graphs in memory", 693)
    return g


# --- renderer ------------------------------------------------------------------

W_PT, H_PT = 396.0, 288.0
L, R, B, T = 52.0, 16.0, 40.0, 20.0
BOTTOM_TITLE_STEP = 18


def _canvas_size(g):
    """(width, height) of a graph's canvas: a combined graph's own `canvas`, else the panel width and the height
    grown by its bottom-title lines."""
    if "canvas" in g:
        return g["canvas"]
    return g.get("width", W_PT), g.get("height", H_PT) + BOTTOM_TITLE_STEP * len(g.get("b2title_lines", ()))


def _canvas_width(g):
    return _canvas_size(g)[0]


def _canvas_height(g):
    return _canvas_size(g)[1]


def _bottom_title_shapes(g, width, extra):
    size = g.get("b2title_size", 8)
    return [("text", width / 2, 8 + extra - BOTTOM_TITLE_STEP * i, title, "c", size)
            for i, title in enumerate(g.get("b2title_lines", ()), 1)]


def _ticks(lo, hi, n=5):
    span = hi - lo if hi > lo else 1.0
    if not math.isfinite(span):
        raise Unsupported("axis span outside the drawing range")
    interval = span / n
    step = 10.0 ** math.floor(math.log10(interval)) if interval else 0
    if step == 0:
        return [lo, hi]
    for m in (1, 2, 5, 10):
        if span / (step * m) <= n:
            step *= m
            break
    ratio = lo / step
    if not math.isfinite(ratio):
        return [lo, hi] if lo != hi else [lo]
    t = math.ceil(ratio) * step
    out = []
    for _ in range(n + 2):
        if not math.isfinite(t) or t - hi > 1e-9 * span:
            break
        out.append(round(t, 12))
        next_tick = t + step
        if next_tick <= t:
            break
        t = next_tick
    return out


DEFAULT_BOX = (L, B, W_PT - R, H_PT - T)


def _heading(text, style, width=W_PT, height=H_PT):
    """The graph title. Text shapes are (kind, x, y, s, anchor, size, colour): size None is the
    default 8 pt, colour None is black. A plain style carries its heading colour at index 6."""
    shape = ("text", width / 2, height - 14, text, "c")
    return (*shape, None, style.heading) if style.background is not None else shape


def _background(style, width=W_PT, height=H_PT):
    if style.background is None:
        return []
    return [("fill", [(0, 0), (width, 0), (width, height), (0, height)], style.background, "background")]


def plot_background(style, box=DEFAULT_BOX, width=W_PT, height=H_PT):
    """Paint the graph paper and the plot rectangle before drawing any marks."""
    shapes = _background(style, width, height)
    left, bottom, right, top = box
    corners = [(left, bottom), (right, bottom), (right, top), (left, top)]
    if style.plot_fill is not None:
        shapes.append(("fill", corners, style.plot_fill, None))
    if style.plot_frame is not None:
        for i, end in enumerate(corners):
            shapes.append(("line", *corners[i - 1], *end, style.plot_frame, 0.5, None))
    return shapes


def major_grid(style, xs=(), ys=(), box=DEFAULT_BOX):
    color, width = style.major_grid
    left, bottom, right, top = box
    return [("line", x, bottom, x, top, color, width, None) for x in xs if left < x < right] + [
        ("line", left, y, right, y, color, width, None) for y in ys if bottom < y < top]


def _plot_box(shapes, width, height):
    """The rectangle the twoway layout put its axes on. It moves with a legend, category
    headings and bottom titles, so read it from the two untagged axis strokes."""
    left, bottom, right, top = L, B, width - R, height - T
    found_x = found_y = False
    for shape in shapes:
        if shape[0] != "line" or shape[-1] is not None or shape[5] is not None:
            continue
        _, x0, y0, x1, y1 = shape[:5]
        if not found_x and y0 == y1 and x1 - x0 > 4:
            left, bottom, right, found_x = x0, y0, x1, True
        elif not found_y and x0 == x1 and y1 - y0 > 4:
            top, found_y = y1, True
    return left, bottom, right, top


def _twoway_layout(g, style):
    from .twoway import layout

    shapes = layout(g)
    width, height = _canvas_width(g), _canvas_height(g)
    box = _plot_box(shapes, width, height)
    left, bottom = box[:2]
    # The renderer uses untagged four-point strokes for axis ticks. Use their
    # positions directly so that ranges, log scales and named ticks stay aligned.
    xs, ys = [], []
    x_grid, y_grid = g.get("x_grid"), g.get("y_grid", style.y_grid)
    if x_grid or y_grid:
        for shape in shapes:
            if shape[0] == "line" and shape[-1] is None:
                _, x0, y0, x1, y1, *_ = shape
                if x_grid and x0 == x1 and (y0, y1) == (bottom, bottom - 4):
                    xs.append(x0)
                if y_grid and y0 == y1 and (x0, x1) == (left, left - 4):
                    ys.append(y0)
    if g["title"]:
        heading = _heading(g["title"], style, width, height)
        own = g.get("title_style", ())
        if own:
            # An explicit size()/color() on the title (by() subtitle) wins over the scheme's heading.
            slots = [*heading[5:7], None, None][:2]
            slots[:len(own)] = own
            heading = (*heading[:5], *slots)
        shapes[-1] = heading
    return plot_background(style, box, width, height) + major_grid(style, xs, ys, box) + shapes


def _layout(g, xlim=None, ylim=None, *, budget=None, depth=0, show_legend=True, default_style=DEFAULT_STYLE):
    if budget is None and g.get("bounded"):
        budget = _LayoutBudget(GPH_PANEL_LIMIT, GPH_DRAW_LIMIT)
    if budget:
        budget.enter(depth)
    style = g.get("drawing_style", default_style)
    if g.get("kind") == "combine":
        return _combine_layout(g, budget, depth, style)
    if g.get("kind") == "matrix_panels":
        from .coefplot_matrix import layout
        shapes = layout(g)
    elif g.get("kind") == "category":
        from .graph_cat import layout
        shapes = layout(g)
    elif g.get("kind") == "twoway":
        shapes = _twoway_layout(g, style)
    elif g.get("kind") == "vioplot":
        from .vioplot import layout
        shapes = layout(g, xlim, ylim)
    elif g.get("kind") == "catplot":
        from .catplot import layout
        shapes = layout(g, show_legend=show_legend)
    elif g.get("kind") == "box":
        from .graph_box import layout
        shapes = layout(g)
    elif g.get("kind") == "saved":
        shapes = g["shapes"]
    else:
        shapes = _hist_layout(g, style)
    if budget:
        budget.charge(shapes)
    return shapes


def _hist_layout(g, style):
    edges, h = g["edges"], g["heights"]
    x0, x1 = float(edges[0]), float(edges[-1])
    ymax = float(max(h.max(), g["curve"][1].max() if "curve" in g else 0)) or 1.0
    ymax *= 1.05
    sx = lambda x: L + (x - x0) / (x1 - x0 or 1) * (W_PT - L - R)
    sy = lambda y: B + y / ymax * (H_PT - B - T)
    xt, yt = _ticks(x0, x1), _ticks(0, ymax)
    shapes = plot_background(style)
    shapes += major_grid(style, map(sx, xt) if g.get("x_grid") else (),
                         map(sy, yt) if g.get("y_grid", style.y_grid) else ())
    for i in range(len(h)):
        shapes.append(("rect", sx(edges[i]), sy(0), sx(edges[i + 1]) - sx(edges[i]), sy(h[i]) - sy(0), None, None))
    if "curve" in g:
        xs, ys = g["curve"]
        shapes.append(("poly", [(sx(a), sy(b)) for a, b in zip(xs, ys)], None, 1.0, None))
    shapes.append(("line", L, B, W_PT - R, B, None, 0.5, None))
    shapes.append(("line", L, B, L, H_PT - T, None, 0.5, None))
    for t in xt:
        shapes.append(("line", sx(t), B, sx(t), B - 4, None, 0.5, None))
        shapes.append(("text", sx(t), B - 14, gnum(t, 9), "c"))
    for t in yt:
        shapes.append(("line", L, sy(t), L - 4, sy(t), None, 0.5, None))
        shapes.append(("text", L - 6, sy(t) - 3, gnum(t, 9), "r"))
    shapes.append(("text", (L + W_PT - R) / 2, 8, g["xlab"], "c"))
    shapes.append(("vtext", 12, (B + H_PT - T) / 2, g["ylab"]))
    if g.get("title"):
        shapes.append(_heading(g["title"], style))
    return shapes


def _esc(s):
    return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)").encode("latin-1", "replace").decode("latin-1")


def _font_directories():
    home = Path.home()
    yield Path(os.environ.get("XDG_DATA_HOME", home / ".local/share")) / "fonts"
    yield home / ".fonts"
    yield home / "Library/Fonts"
    yield Path("/Library/Fonts")
    yield Path("/System/Library/Fonts")
    yield Path("/usr/local/share/fonts")
    yield Path("/usr/share/fonts")
    if "WINDIR" in os.environ:
        yield Path(os.environ["WINDIR"]) / "Fonts"


def _installed_font(image_font, family):
    """Resolve a font by its family metadata, never by a path from the script."""
    candidate = None
    for directory in _font_directories():
        for file in sorted(directory.rglob("*")):
            if file.suffix.lower() not in (".ttf", ".otf", ".ttc", ".otc"):
                continue
            index = 0
            while True:
                try:
                    font = image_font.truetype(str(file), 8 * figure.SCALE, index=index)
                except OSError:
                    break
                name, weight = font.getname()
                if name.casefold() == family.casefold():
                    if weight.casefold() in ("regular", "book", "normal", "roman"):
                        return font
                    if candidate is None:
                        candidate = font
                if file.suffix.lower() not in (".ttc", ".otc"):
                    break
                index += 1
    return candidate


def _raster(shapes, width, height, family):
    if family is None:
        return figure.raster(shapes, width, height)
    try:
        from PIL import Image, ImageDraw, ImageFont
        font = _installed_font(ImageFont, family)
    except (ImportError, OSError, RuntimeError):
        font = None
    if font is None:
        return figure.raster(shapes, width, height)

    canvas = figure.raster([s for s in shapes if s[0] not in ("text", "vtext")], width, height)
    image = Image.frombytes("RGB", (canvas.w, canvas.h), bytes(canvas.buf))
    pen = ImageDraw.Draw(image)
    sized = {}

    def face(size):
        # The installed face is loaded at 8 pt; a text shape may carry its own size.
        if size not in sized:
            sized[size] = font if size == 8 else font.font_variant(size=max(1, round(size * figure.SCALE)))
        return sized[size]

    for shape in shapes:
        if shape[0] not in ("text", "vtext") or not shape[3]:
            continue
        x = round(shape[1] * figure.SCALE)
        y = round((height - shape[2]) * figure.SCALE)
        if shape[0] == "text":
            size = shape[5] if len(shape) > 5 and shape[5] is not None else 8
            color = figure.rgb(shape[6] if len(shape) > 6 else None, figure.BLACK)
            anchor = {"c": "ms", "r": "rs"}.get(shape[4], "ls")
            pen.text((x, y), shape[3], font=face(size), fill=color, anchor=anchor)
        else:
            left, top, right, bottom = font.getbbox(shape[3], anchor="ms")
            mask = Image.new("L", (right - left, bottom - top))
            ImageDraw.Draw(mask).text((-left, -top), shape[3], font=font, fill=255, anchor="ms")
            image.paste(figure.BLACK, (x + top, y - right), mask.transpose(Image.Transpose.ROTATE_90))
    canvas.buf[:] = image.tobytes()
    return canvas


def _pdf(shapes, height=H_PT, width=W_PT):
    ops = []
    bold = False
    for s in figure.portable_shapes(shapes):
        k = s[0]
        if k == "rect":
            rect = f"{s[1]:.2f} {s[2]:.2f} {s[3]:.2f} {s[4]:.2f} re"
            fill = f"{figure.rgb1(s[5], figure.HIST_FILL)} rg"
            if len(s) > 7 and not s[7]:
                ops.append(f"{fill} {rect} f")
            else:
                ops.append(f"{fill} {figure.rgb1(None, figure.STROKE)} RG 0.5 w {rect} B")
        elif k == "fill":
            pts = s[1]
            ops.append(f"{figure.rgb1(s[2], figure.HIST_FILL)} rg {pts[0][0]:.2f} {pts[0][1]:.2f} m "
                       + " ".join(f"{a:.2f} {b:.2f} l" for a, b in pts[1:]) + " h f")
        elif k == "poly":
            pts = s[1]
            ops.append(f"{figure.rgb1(s[2], figure.BLACK)} RG {(s[3] or 1):.2f} w {pts[0][0]:.2f} {pts[0][1]:.2f} m "
                       + " ".join(f"{a:.2f} {b:.2f} l" for a, b in pts[1:]) + " S")
        elif k == "line":
            ops.append(f"{figure.rgb1(s[5], figure.BLACK)} RG {(s[6] or 0.5):.2f} w {s[1]:.2f} {s[2]:.2f} m "
                       f"{s[3]:.2f} {s[4]:.2f} l S")
        elif k == "dot":
            x, y, r = s[1], s[2], s[5] if len(s) > 5 else figure.DOT_RADIUS
            c = 0.5523 * r
            ops.append(f"{figure.rgb1(s[3], figure.BLACK)} rg {x + r:.2f} {y:.2f} m "
                       f"{x + r:.2f} {y + c:.2f} {x + c:.2f} {y + r:.2f} {x:.2f} {y + r:.2f} c "
                       f"{x - c:.2f} {y + r:.2f} {x - r:.2f} {y + c:.2f} {x - r:.2f} {y:.2f} c "
                       f"{x - r:.2f} {y - c:.2f} {x - c:.2f} {y - r:.2f} {x:.2f} {y - r:.2f} c "
                       f"{x + c:.2f} {y - r:.2f} {x + r:.2f} {y - c:.2f} {x + r:.2f} {y:.2f} c f")
        elif k == "text":
            size = s[5] if len(s) > 5 and s[5] is not None else 8
            text_width = len(s[3]) * 4.4 * size / 8
            x = s[1] - (text_width / 2 if s[4] == "c" else text_width if s[4] == "r" else 0)
            # Uncoloured text keeps the tip's "0 0 0" bytes; only an explicit colour is written out.
            color = figure.rgb1(s[6], figure.BLACK) if len(s) > 6 and s[6] is not None else "0 0 0"
            font = "F2" if len(s) > 7 and s[7] else "F1"
            bold |= font == "F2"
            ops.append(f"{color} rg BT /{font} {size:g} Tf {x:.2f} {s[2]:.2f} Td ({_esc(s[3])}) Tj ET")
        elif k == "vtext":
            size = s[4] if len(s) > 4 else 8
            ink = figure.rgb1(s[5], figure.BLACK) if len(s) > 5 else "0 0 0"
            y = s[2] - len(s[3]) * 2.2 * size / 8
            ops.append(f"{ink} rg BT /F1 {size:g} Tf 0 1 -1 0 {s[1]:.2f} {y:.2f} Tm ({_esc(s[3])}) Tj ET")
    content = "\n".join(ops).encode("latin-1")
    fonts = "/F1 5 0 R /F2 6 0 R" if bold else "/F1 5 0 R"
    objs = [b"<< /Type /Catalog /Pages 2 0 R >>",
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {width:.0f} {height:.0f}] /Contents 4 0 R "
            f"/Resources << /Font << {fonts} >> >> >>".encode(),
            b"<< /Length " + str(len(content)).encode() + b" >>\nstream\n" + content + b"\nendstream",
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    if bold:
        objs.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>")
    out = bytearray(b"%PDF-1.4\n")
    offs = []
    for i, o in enumerate(objs, 1):
        offs.append(len(out))
        out += f"{i} 0 obj\n".encode() + o + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    for o in offs:
        out += f"{o:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return bytes(out)


def _svg(shapes, height=H_PT, width=W_PT, face=None):
    y = lambda v: height - v
    hexc = lambda col, default: col or default
    family = "Helvetica"
    if face is not None:
        css_face = face.replace("\\", "\\\\").replace("'", "\\'")
        family = f"'{css_face}', Helvetica, sans-serif"
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width:.0f}" height="{height:.0f}" '
             f'font-family={quoteattr(family)} font-size="8">']
    for s in shapes:
        k = s[0]
        if k == "rect":
            stroke = 'stroke="none"' if len(s) > 7 and not s[7] else f'stroke="{figure.STROKE}" stroke-width="0.5"'
            parts.append(f'<rect x="{s[1]:.2f}" y="{y(s[2] + s[4]):.2f}" width="{s[3]:.2f}" height="{s[4]:.2f}" '
                         f'fill="{hexc(s[5], figure.HIST_FILL)}" {stroke}/>')
        elif k == "fill":
            if len(s) > 3 and s[3] == "background":  # graph box fills carry no tag
                (x0, y0), _, (x1, y1), _ = s[1]
                parts.append(f'<rect x="{x0:.2f}" y="{y(y1):.2f}" width="{x1 - x0:.2f}" '
                             f'height="{y1 - y0:.2f}" fill="{s[2]}"/>')
            else:
                parts.append(f'<polygon fill="{hexc(s[2], figure.HIST_FILL)}" stroke="none" points="'
                             + " ".join(f"{a:.2f},{y(b):.2f}" for a, b in s[1]) + '"/>')
        elif k == "poly":
            parts.append(f'<polyline fill="none" stroke="{hexc(s[2], "#000000")}" stroke-width="{(s[3] or 1):g}" points="'
                         + " ".join(f"{a:.2f},{y(b):.2f}" for a, b in s[1]) + '"/>')
        elif k == "line":
            dash = f' stroke-dasharray="{s[8][0]} {s[8][1]}"' if len(s) > 8 else ""
            parts.append(f'<line x1="{s[1]:.2f}" y1="{y(s[2]):.2f}" x2="{s[3]:.2f}" y2="{y(s[4]):.2f}" '
                         f'stroke="{hexc(s[5], "#000000")}" stroke-width="{(s[6] or 0.5):g}"{dash}/>')
        elif k == "dot":
            radius = s[5] if len(s) > 5 else figure.DOT_RADIUS
            parts.append(f'<circle cx="{s[1]:.2f}" cy="{y(s[2]):.2f}" r="{radius:g}" fill="{hexc(s[3], "#000000")}"/>')
        elif k == "ring":
            parts.append(f'<circle cx="{s[1]:.2f}" cy="{y(s[2]):.2f}" r="{s[3]:g}" fill="{s[4]}" '
                         f'stroke="{s[5]}" stroke-width="{s[6]:g}"/>')
        elif k == "text":
            anchor = {"c": "middle", "r": "end"}.get(s[4], "start")
            t = escape(s[3])
            size = f' font-size="{s[5]:g}"' if len(s) > 5 and s[5] is not None else ""
            color = f' fill="{s[6]}"' if len(s) > 6 and s[6] is not None else ""
            bold = ' font-weight="bold"' if len(s) > 7 and s[7] else ""
            parts.append(f'<text x="{s[1]:.2f}" y="{y(s[2]):.2f}" text-anchor="{anchor}"{size}{color}{bold}>{t}</text>')
        elif k == "vtext":
            t = escape(s[3])
            size = f' font-size="{s[4]:g}"' if len(s) > 4 else ""
            ink = f' fill="{s[5]}"' if len(s) > 5 else ""
            parts.append(f'<text transform="translate({s[1]:.2f},{y(s[2]):.2f}) rotate(-90)" '
                         f'text-anchor="middle"{size}{ink}>{t}</text>')
    parts.append("</svg>")
    # SVG is UTF-8 XML and cannot hold a raw byte that is not UTF-8: a kept byte (a surrogate escape) is drawn as
    # U+FFFD, as any UTF-8 reader of the log shows it.
    return "\n".join(parts).encode("utf-8", "surrogateescape").decode("utf-8", "replace").encode()
