"""EPS, PNG and TIFF writers for the shapes graph.py lays out. Standard library only (zlib for PNG, PackBits for TIFF), so they also run
in the browser build. The figure is ours: a 5x7 bitmap font, no anti-aliasing, no attempt at any other program's look.

Shapes (points, origin bottom-left):
  ("rect", x, y, w, h, fill, tag)            ("line", x0, y0, x1, y1, colour, width, tag)
  ("poly", pts, colour, width, tag)          ("fill", pts, colour, tag)
  ("dot", x, y, colour, tag)                 ("text", x, y, str, "l"|"c"|"r")    ("vtext", x, y, str)
A colour of None means the default for that shape. Colours are "#rrggbb".
Horizontal text may include a sixth item for its point size (None: 8), a seventh for its colour (None: black)
and an eighth bold flag. Lines may include a dash pair.
The optional final flag on a rect disables its outline. Rings carry a radius, fill, stroke and width.
Vertical text may end with size and colour. Dots may end with a radius.
"""
import math
import re
import struct
import zlib

HIST_FILL = "#5b7899"
STROKE = "#333f4d"
BLACK = "#000000"
DOT_RADIUS = 2.2


def rgb(col, default):
    col = col or default
    return tuple(int(col[i:i + 2], 16) for i in (1, 3, 5))


def rgb1(col, default):
    return " ".join(f"{v / 255:.3f}" for v in rgb(col, default))


def portable_shapes(shapes):
    """Expand dashed lines and rings for writers that use filled polygons and solid strokes."""
    for shape in shapes:
        if shape[0] == "ring":
            _, x, y, radius, fill, stroke, width = shape
            angles = [math.tau * i / 24 for i in range(25)]
            points = [(x + radius * math.cos(a), y + radius * math.sin(a)) for a in angles]
            yield ("fill", points, fill, None)
            yield ("poly", points, stroke, width, None)
        elif shape[0] == "line" and len(shape) > 8:
            _, x0, y0, x1, y1, color, width, tag, (dash, gap) = shape
            length = math.hypot(x1 - x0, y1 - y0)
            if length:
                dx, dy = (x1 - x0) / length, (y1 - y0) / length
                for start in range(0, math.ceil(length), dash + gap):
                    end = min(length, start + dash)
                    yield ("line", x0 + dx * start, y0 + dy * start, x0 + dx * end, y0 + dy * end,
                           color, width, tag)
        else:
            yield shape


# --- EPS --------------------------------------------------------------------------

def _ps(s):
    s = s.encode("latin-1", "replace").decode("latin-1")
    return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def eps(shapes, w_pt, h_pt):
    o = ["%!PS-Adobe-3.0 EPSF-3.0", f"%%BoundingBox: 0 0 {w_pt:.0f} {h_pt:.0f}", "%%Pages: 1", "%%EndComments",
         "/m {moveto} def /l {lineto} def /rgb {setrgbcolor} def",
         "/Helvetica findfont 8 scalefont setfont", "1 setlinecap 1 setlinejoin"]

    def path(pts):
        return f"newpath {pts[0][0]:.2f} {pts[0][1]:.2f} m " + " ".join(f"{a:.2f} {b:.2f} l" for a, b in pts[1:])

    for s in portable_shapes(shapes):
        k = s[0]
        if k == "rect":
            x, y, w, h = s[1:5]
            p = f"newpath {x:.2f} {y:.2f} m {x + w:.2f} {y:.2f} l {x + w:.2f} {y + h:.2f} l {x:.2f} {y + h:.2f} l closepath"
            if len(s) > 7 and not s[7]:
                o.append(f"{rgb1(s[5], HIST_FILL)} rgb {p} fill")
            else:
                o.append(f"gsave {rgb1(s[5], HIST_FILL)} rgb {p} fill grestore 0.5 setlinewidth {rgb1(None, STROKE)} rgb "
                         f"{p} stroke")
        elif k == "fill":
            o.append(f"{rgb1(s[2], HIST_FILL)} rgb {path(s[1])} closepath fill")
        elif k == "poly":
            o.append(f"{s[3] or 1:.2f} setlinewidth {rgb1(s[2], BLACK)} rgb {path(s[1])} stroke")
        elif k == "line":
            o.append(f"{(s[6] or 0.5):.2f} setlinewidth {rgb1(s[5], BLACK)} rgb newpath {s[1]:.2f} {s[2]:.2f} m "
                     f"{s[3]:.2f} {s[4]:.2f} l stroke")
        elif k == "dot":
            radius = s[5] if len(s) > 5 else DOT_RADIUS
            o.append(f"{rgb1(s[3], BLACK)} rgb newpath {s[1]:.2f} {s[2]:.2f} {radius:g} 0 360 arc fill")
        elif k == "text":
            shift = {"c": " dup stringwidth pop 2 div neg 0 rmoveto", "r": " dup stringwidth pop neg 0 rmoveto"}.get(s[4], "")
            color = rgb1(s[6], BLACK) if len(s) > 6 and s[6] is not None else "0 0 0"
            text = f"{color} rgb {s[1]:.2f} {s[2]:.2f} m ({_ps(s[3])}){shift} show"
            bold = len(s) > 7 and s[7]
            if (len(s) > 5 and s[5] is not None) or bold:
                font = "Helvetica-Bold" if bold else "Helvetica"
                size = s[5] if s[5] is not None else 8
                text = f"gsave /{font} findfont {size:g} scalefont setfont {text} grestore"
            o.append(text)
        elif k == "vtext":
            ink = rgb1(s[5], BLACK) if len(s) > 5 else "0 0 0"
            font = f"/Helvetica findfont {s[4]:g} scalefont setfont " if len(s) > 4 else ""
            o.append(f"{ink} rgb gsave {font}{s[1]:.2f} {s[2]:.2f} translate 90 rotate 0 0 m ({_ps(s[3])}) "
                     f"dup stringwidth pop 2 div neg 0 rmoveto show grestore")
    o += ["showpage", "%%EOF", ""]
    return "\n".join(o).encode("latin-1")


# --- bitmap font (5 columns, rows from the top; cap height 7) -----------------------

_FULL = {
    "0": ".###. #...# #..## #.#.# ##..# #...# .###.", "1": "..#.. .##.. ..#.. ..#.. ..#.. ..#.. .###.",
    "2": ".###. #...# ....# ...#. ..#.. .#... #####", "3": ".###. #...# ....# ..##. ....# #...# .###.",
    "4": "...#. ..##. .#.#. #..#. ##### ...#. ...#.", "5": "##### #.... ####. ....# ....# #...# .###.",
    "6": ".###. #.... #.... ####. #...# #...# .###.", "7": "##### ....# ...#. ..#.. .#... .#... .#...",
    "8": ".###. #...# #...# .###. #...# #...# .###.", "9": ".###. #...# #...# .#### ....# ....# .###.",
    "A": ".###. #...# #...# ##### #...# #...# #...#", "B": "####. #...# #...# ####. #...# #...# ####.",
    "C": ".###. #...# #.... #.... #.... #...# .###.", "D": "####. #...# #...# #...# #...# #...# ####.",
    "E": "##### #.... #.... ####. #.... #.... #####", "F": "##### #.... #.... ####. #.... #.... #....",
    "G": ".###. #...# #.... #.### #...# #...# .####", "H": "#...# #...# #...# ##### #...# #...# #...#",
    "I": ".###. ..#.. ..#.. ..#.. ..#.. ..#.. .###.", "J": "..### ...#. ...#. ...#. ...#. #..#. .##..",
    "K": "#...# #..#. #.#.. ##... #.#.. #..#. #...#", "L": "#.... #.... #.... #.... #.... #.... #####",
    "M": "#...# ##.## #.#.# #.#.# #...# #...# #...#", "N": "#...# ##..# #.#.# #..## #...# #...# #...#",
    "O": ".###. #...# #...# #...# #...# #...# .###.", "P": "####. #...# #...# ####. #.... #.... #....",
    "Q": ".###. #...# #...# #...# #.#.# #..#. .##.#", "R": "####. #...# #...# ####. #.#.. #..#. #...#",
    "S": ".#### #.... #.... .###. ....# ....# ####.", "T": "##### ..#.. ..#.. ..#.. ..#.. ..#.. ..#..",
    "U": "#...# #...# #...# #...# #...# #...# .###.", "V": "#...# #...# #...# #...# #...# .#.#. ..#..",
    "W": "#...# #...# #...# #.#.# #.#.# ##.## #...#", "X": "#...# #...# .#.#. ..#.. .#.#. #...# #...#",
    "Y": "#...# #...# .#.#. ..#.. ..#.. ..#.. ..#..", "Z": "##### ....# ...#. ..#.. .#... #.... #####",
    "b": "#.... #.... ####. #...# #...# #...# ####.", "d": "....# ....# .#### #...# #...# #...# .####",
    "f": "..##. .#..# .#... ###.. .#... .#... .#...", "h": "#.... #.... ####. #...# #...# #...# #...#",
    "i": "..#.. ..... .##.. ..#.. ..#.. ..#.. .###.", "k": "#.... #.... #..#. #.#.. ##... #.#.. #..#.",
    "l": ".##.. ..#.. ..#.. ..#.. ..#.. ..#.. .###.", "t": ".#... .#... ###.. .#... .#... .#..# ..##.",
    "j": "...#. ..... ..##. ...#. ...#. ...#. ...#. #..#. .##..",
    ".": "..... ..... ..... ..... ..... ..##. ..##.", ",": "..... ..... ..... ..... ..... ..##. ..#..",
    "-": "..... ..... ..... ##### ..... ..... .....", "+": "..... ..#.. ..#.. ##### ..#.. ..#.. .....",
    ":": "..... ..##. ..##. ..... ..##. ..##. .....", ";": "..... ..##. ..##. ..... ..##. ..#.. .#...",
    "(": "...#. ..#.. .#... .#... .#... ..#.. ...#.", ")": ".#... ..#.. ...#. ...#. ...#. ..#.. .#...",
    "/": "....# ....# ...#. ..#.. .#... #.... #....", "\\": "#.... #.... .#... ..#.. ...#. ....# ....#",
    "%": "##..# ##..# ...#. ..#.. .#... #..## #..##", "_": "..... ..... ..... ..... ..... ..... #####",
    "'": "..#.. ..#.. .#... ..... ..... ..... .....", '"': ".#.#. .#.#. .#.#. ..... ..... ..... .....",
    "=": "..... ..... ##### ..... ##### ..... .....", "<": "...#. ..#.. .#... #.... .#... ..#.. ...#.",
    ">": ".#... ..#.. ...#. ....# ...#. ..#.. .#...", "[": ".###. .#... .#... .#... .#... .#... .###.",
    "]": ".###. ...#. ...#. ...#. ...#. ...#. .###.", "!": "..#.. ..#.. ..#.. ..#.. ..#.. ..... ..#..",
    "?": ".###. #...# ....# ...#. ..#.. ..... ..#..", "*": "..... #.#.# .###. ##### .###. #.#.# .....",
    "#": ".#.#. .#.#. ##### .#.#. ##### .#.#. .#.#.", "&": ".##.. #..#. #.#.. .#... #.#.# #..#. .##.#",
    "@": ".###. #...# #.### #.#.# #.### #.... .####", "$": "..#.. .#### #.#.. .###. ..#.# ####. ..#..",
    "^": "..#.. .#.#. #...# ..... ..... ..... .....", "~": "..... ..... .##.# #.##. ..... ..... .....",
    "|": "..#.. ..#.. ..#.. ..#.. ..#.. ..#.. ..#..", "{": "..##. ..#.. ..#.. .#... ..#.. ..#.. ..##.",
    "}": ".##.. ..#.. ..#.. ...#. ..#.. ..#.. .##..", "`": ".#... ..#.. ..... ..... ..... ..... .....",
    " ": "..... ..... ..... ..... ..... ..... .....",
}
# x-height letters: five rows, sitting on the baseline (two blank rows above)
_LOW = {
    "a": ".###. ....# .#### #...# .####", "c": ".###. #...# #.... #...# .###.", "e": ".###. #...# ##### #.... .###.",
    "m": "##.#. #.#.# #.#.# #.#.# #.#.#", "n": "####. #...# #...# #...# #...#", "o": ".###. #...# #...# #...# .###.",
    "r": "#.##. ##..# #.... #.... #....", "s": ".#### #.... .###. ....# ####.", "u": "#...# #...# #...# #...# .####",
    "v": "#...# #...# #...# .#.#. ..#..", "w": "#...# #...# #.#.# #.#.# .#.#.", "x": "#...# .#.#. ..#.. .#.#. #...#",
    "z": "##### ...#. ..#.. .#... #####",
}
# descender letters: five body rows and two below the baseline
_DESC = {
    "g": ".#### #...# #...# #...# .#### ....# .###.", "p": "####. #...# #...# #...# ####. #.... #....",
    "q": ".#### #...# #...# #...# .#### ....# ....#", "y": "#...# #...# #...# .#### ....# ....# .###.",
}
ROWS = 9  # glyph height: 7 above the baseline row plus two descender rows


def _glyph(spec, lead):
    rows = ["....."] * lead + spec.split()
    rows += ["....."] * (ROWS - len(rows))
    return rows


FONT = {c: _glyph(s, 0) for c, s in _FULL.items()}
FONT.update({c: _glyph(s, 2) for c, s in _LOW.items()})
FONT.update({c: _glyph(s, 2) for c, s in _DESC.items()})
FONT["?"] = _glyph(_FULL["?"], 0)


def _glyph_for(ch):
    return FONT.get(ch) or FONT["?"]


# --- PNG --------------------------------------------------------------------------

SCALE = 3          # pixels per point
PIX = 2            # pixels per font cell


class Canvas:
    def __init__(self, w_pt, h_pt):
        self.w = int(round(w_pt * SCALE))
        self.h = int(round(h_pt * SCALE))
        self.buf = bytearray(b"\xff" * (self.w * self.h * 3))

    def px(self, x, y, col):
        if 0 <= x < self.w and 0 <= y < self.h:
            i = (y * self.w + x) * 3
            self.buf[i:i + 3] = bytes(col)

    def hspan(self, y, x0, x1, col):
        if not 0 <= y < self.h:
            return
        x0, x1 = max(x0, 0), min(x1, self.w)
        if x1 > x0:
            i = (y * self.w + x0) * 3
            self.buf[i:i + 3 * (x1 - x0)] = bytes(col) * (x1 - x0)

    def polygon_rows(self, pts):
        ys = [p[1] for p in pts]
        return range(max(int(min(ys)), 0), min(int(max(ys)) + 1, self.h - 1) + 1)

    def polygon(self, pts, col):
        """Even-odd scanline fill; pts in pixel coordinates, y down."""
        n = len(pts)
        for y in self.polygon_rows(pts):
            yc = y + 0.5
            xs = []
            for i in range(n):
                (ax, ay), (bx, by) = pts[i], pts[(i + 1) % n]
                if (ay <= yc < by) or (by <= yc < ay):
                    xs.append(ax + (yc - ay) / (by - ay) * (bx - ax))
            xs.sort()
            for a, b in zip(xs[::2], xs[1::2]):
                self.hspan(y, int(round(a)), int(round(b)), col)

    def line(self, x0, y0, x1, y1, width, col):
        dx, dy = x1 - x0, y1 - y0
        d = (dx * dx + dy * dy) ** 0.5
        hw = max(width / 2, 0.5)
        if d == 0:
            self.polygon([(x0 - hw, y0 - hw), (x0 + hw, y0 - hw), (x0 + hw, y0 + hw), (x0 - hw, y0 + hw)], col)
            return
        nx, ny = -dy / d * hw, dx / d * hw
        self.polygon([(x0 + nx, y0 + ny), (x1 + nx, y1 + ny), (x1 - nx, y1 - ny), (x0 - nx, y0 - ny)], col)

    def disc(self, cx, cy, r, col):
        for y in range(int(cy - r), int(cy + r) + 1):
            for x in range(int(cx - r), int(cx + r) + 1):
                if (x + 0.5 - cx) ** 2 + (y + 0.5 - cy) ** 2 <= r * r:
                    self.px(x, y, col)

    def text(self, x, y, s, align, vertical=False, size=8, color=(0, 0, 0), bold=False):
        """x, y in pixels: the anchor on the baseline (vertical: text runs upward, centred on y)."""
        cell = PIX * size / 8
        adv = 6 * cell
        width = len(s) * adv - cell
        if vertical:
            x0, y0 = x, y + width // 2
        else:
            x0, y0 = x - (width // 2 if align == "c" else width if align == "r" else 0), y
        for n, ch in enumerate(s):
            for r, row in enumerate(_glyph_for(ch)):
                for c, v in enumerate(row):
                    if v != "#":
                        continue
                    # Snap adjacent cells to shared edges. Row 6 is the baseline.
                    gx, gy = n * adv + c * cell, (r - 6) * cell
                    for a in range(round(gx), round(gx + cell)):
                        for b in range(round(gy), round(gy + cell)):
                            if vertical:
                                self.px(int(x0 + b), int(y0 - a), color)
                            else:
                                self.px(int(x0 + a), int(y0 + b), color)
                                if bold:
                                    self.px(int(x0 + a + 1), int(y0 + b), color)

    def png(self):
        raw = bytearray()
        stride = self.w * 3
        for y in range(self.h):
            raw.append(0)
            raw += self.buf[y * stride:(y + 1) * stride]

        def chunk(t, d):
            c = struct.pack(">I", len(d)) + t + d
            return c + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)

        return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", self.w, self.h, 8, 2, 0, 0, 0))
                + chunk(b"IDAT", zlib.compress(bytes(raw), 9)) + chunk(b"IEND", b""))

    def tif(self):
        """Baseline TIFF 6.0 (Adobe, 1992, sections 2, 6 and 9): little-endian, RGB, 8 bits per sample, PackBits,
        one strip, 72 pixels per inch. Baseline readers must accept every field used here."""
        stride = self.w * 3
        pixels = b"".join(_packbits(bytes(self.buf[y * stride:(y + 1) * stride])) for y in range(self.h))
        n_tags = 12
        ifd = 8
        extra = ifd + 2 + n_tags * 12 + 4             # BitsPerSample (3 SHORTs), then two RATIONALs, then pixels
        bps, xres, yres, data = extra, extra + 6, extra + 14, extra + 22
        tags = [(256, 4, 1, self.w), (257, 4, 1, self.h), (258, 3, 3, bps), (259, 3, 1, 32773), (262, 3, 1, 2),
                (273, 4, 1, data), (277, 3, 1, 3), (278, 4, 1, self.h), (279, 4, 1, len(pixels)),
                (282, 5, 1, xres), (283, 5, 1, yres), (296, 3, 1, 2)]
        assert len(tags) == n_tags
        out = bytearray(b"II*\x00" + struct.pack("<I", ifd) + struct.pack("<H", n_tags))
        for tag, typ, count, val in tags:
            # A SHORT that fits is left-justified in the 4-byte value field (TIFF 6.0, section 2).
            out += struct.pack("<HHI", tag, typ, count) + (struct.pack("<HH", val, 0) if typ == 3 and count == 1
                                                           else struct.pack("<I", val))
        out += struct.pack("<I", 0)                   # no next IFD
        out += struct.pack("<HHH", 8, 8, 8) + struct.pack("<II", 72, 1) * 2
        assert len(out) == data
        return bytes(out) + pixels


_RUN = re.compile(rb"(.)\1{2,}", re.S)


def _packbits(row):
    """PackBits (TIFF 6.0, section 9) for one row: runs of 3 or more equal bytes as a repeat, the rest as literals,
    each piece at most 128 bytes."""
    out = bytearray()

    def literal(b):
        for i in range(0, len(b), 128):
            piece = b[i:i + 128]
            out.append(len(piece) - 1)
            out.extend(piece)

    pos = 0
    for m in _RUN.finditer(row):
        literal(row[pos:m.start()])
        n = m.end() - m.start()
        while n:
            k = min(n, 128)
            if k < 3:                               # a tail of 1 or 2 left after 128-byte pieces
                literal(row[m.end() - n:m.end()])
                break
            out.append(257 - k)
            out.append(row[m.start()])
            n -= k
        pos = m.end()
    literal(row[pos:])
    return bytes(out)


def png(shapes, w_pt, h_pt):
    return raster(shapes, w_pt, h_pt).png()


def tif(shapes, w_pt, h_pt):
    """The same pixels as png(), as a TIFF."""
    return raster(shapes, w_pt, h_pt).tif()


RASTER_WORK_LIMIT = 32_000_000


class _RasterBudget(Canvas):
    """Count clipped scanline work using the raster renderer's own geometry."""

    def __init__(self, w_pt, h_pt):
        self.w = int(round(w_pt * SCALE))
        self.h = int(round(h_pt * SCALE))
        self.remaining = RASTER_WORK_LIMIT

    def charge(self, work):
        self.remaining -= work
        if self.remaining < 0:
            from ..errors import Unsupported
            raise Unsupported("graph combine saved raster drawing is too large")

    def polygon(self, pts, col):
        rows = len(self.polygon_rows(pts))
        xs = [p[0] for p in pts]
        width = max(0, min(self.w, round(max(xs))) - max(0, round(min(xs))))
        edges = len(pts)
        # Each row scans the edges, sorts crossings, and paints disjoint spans.
        self.charge(edges + rows * (edges * (2 + edges.bit_length()) + width))

    def disc(self, cx, cy, r, col):
        self.charge((int(cy + r) - int(cy - r) + 1) * (int(cx + r) - int(cx - r) + 1))

    def text(self, x, y, s, align, vertical=False, size=8, color=(0, 0, 0), bold=False):
        cell = PIX * size / 8
        # Bold paints each glyph cell twice (the canvas's one-pixel offset copy).
        self.charge(len(s) * ROWS * 5 * (1 + (2 if bold else 1) * cell * cell))


def check_raster_work(shapes, w_pt, h_pt):
    _draw_raster(shapes, h_pt, _RasterBudget(w_pt, h_pt))


def raster(shapes, w_pt, h_pt):
    cv = Canvas(w_pt, h_pt)
    _draw_raster(shapes, h_pt, cv)
    return cv


def _draw_raster(shapes, h_pt, cv):
    X = lambda v: v * SCALE
    Y = lambda v: (h_pt - v) * SCALE
    seen = set()
    for s in portable_shapes(shapes):
        k = s[0]
        if k == "rect":
            x, y, w, h = s[1:5]
            x0, x1, y0, y1 = X(x), X(x + w), Y(y + h), Y(y)
            cv.polygon([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], rgb(s[5], HIST_FILL))
            if len(s) == 7 or s[7]:
                sc = rgb(None, STROKE)
                for a, b, c, d in ((x0, y0, x1, y0), (x1, y0, x1, y1), (x1, y1, x0, y1), (x0, y1, x0, y0)):
                    cv.line(a, b, c, d, 1.0, sc)
        elif k == "fill":
            cv.polygon([(X(a), Y(b)) for a, b in s[1]], rgb(s[2], HIST_FILL))
        elif k == "poly":
            col, wd = rgb(s[2], BLACK), (s[3] or 1) * SCALE
            p = [(X(a), Y(b)) for a, b in s[1]]
            for (a, b), (c, d) in zip(p, p[1:]):
                cv.line(a, b, c, d, wd, col)
        elif k == "line":
            cv.line(X(s[1]), Y(s[2]), X(s[3]), Y(s[4]), (s[6] or 0.5) * SCALE, rgb(s[5], BLACK))
        elif k == "dot":
            radius = s[5] if len(s) > 5 else DOT_RADIUS
            key = (round(X(s[1])), round(Y(s[2])), s[3], radius)
            if key not in seen:
                seen.add(key)
                cv.disc(X(s[1]), Y(s[2]), radius * SCALE, rgb(s[3], BLACK))
        elif k == "text":
            cv.text(int(X(s[1])), int(Y(s[2])), s[3], s[4], size=s[5] if len(s) > 5 and s[5] is not None else 8,
                    color=rgb(s[6] if len(s) > 6 else None, BLACK), bold=len(s) > 7 and s[7])
        elif k == "vtext":
            cv.text(int(X(s[1])), int(Y(s[2])), s[3], "c", vertical=True, size=s[4] if len(s) > 4 else 8,
                    color=rgb(s[5], BLACK) if len(s) > 5 else (0, 0, 0))
