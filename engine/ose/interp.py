"""The interpreter: runs logical lines, handles blocks, prefixes and output."""
import os
import re
import time
from contextlib import contextmanager

import numpy as np

from . import missing as M
from .dataset import Dataset
from .errors import ControlFlow, ExitDo, StataError, Unsupported
from .lexer import Line, logical_lines
from .macro import MacroExpander

from . import expr as X
from .syntax import split_top

DEFAULT_WIDTH = 79
REGISTRY = {}   # full name -> (minlen, handler)


def require_identified_coefficients(fit, names):
    """Refuse reads of terms whose values depend on a collinear omission."""
    support = fit.get("_collinear")
    if support and any(name.removeprefix("o.") in support for name in names):
        raise Unsupported("coefficient depends on which collinear term is omitted")


def command(name, minlen=None, raw=False):
    """Register a command. minlen is the shortest accepted abbreviation."""
    def deco(fn):
        REGISTRY[name] = (minlen or len(name), fn, raw)
        return fn
    return deco


def lookup(word):
    if word in REGISTRY:
        return REGISTRY[word]
    hits = [v for k, v in REGISTRY.items() if k.startswith(word) and len(word) >= v[0]]
    if len(hits) == 1:
        return hits[0]
    return None


class Log:
    def __init__(self, path, name, kind, append=False):
        self.path = path
        self.name = name
        self.kind = kind
        # `append` adds a new session after the file's existing text; anything else starts the file again.
        # A nonempty file whose last byte ends no line gets one line end first, so its last line stays as it was and
        # the new header starts a line of its own. The existing bytes are never changed. The last byte is read from
        # the same open file the session is appended to, so append needs a file the caller can read as well as write;
        # an OSError here (a write-only file, for one) is a file-access failure that `log using` reports.
        if not append:
            self.f = open(path, "w", encoding="utf-8", errors="surrogateescape")
            return
        fd = os.open(path, os.O_RDWR | os.O_APPEND | os.O_CREAT | getattr(os, "O_BINARY", 0), 0o666)
        try:
            size = os.fstat(fd).st_size
            sep = False
            if size:
                os.lseek(fd, size - 1, os.SEEK_SET)
                sep = os.read(fd, 1) not in (b"\n", b"\r")
            self.f = open(fd, "a", encoding="utf-8", errors="surrogateescape")
        except BaseException:
            os.close(fd)
            raise
        if sep:
            self.f.write("\n")


class Block:
    """A braced block: header line, body (lines/blocks), closing line."""

    def __init__(self, head, body, close):
        self.head = head
        self.body = body
        self.close = close


class ProgramBlock(Block):
    """A definition with an unexecuted body and an `end` line."""


class InputBlock(Block):
    """An input command with data rows and an `end` line."""


class Interp:
    def __init__(self, cwd=None, out=None, *, path_maps=(), suggest_path_maps=False, author_paths=False):
        self.ds = Dataset()
        self.data_frames = {}
        self.in_data_frame = False
        self.globals = {"S_ADO": "BASE;SITE;.;PERSONAL;PLUS;OLDPLACE"}
        self.frames = [{}]
        self.scalars = {}
        self.matrices = {}   # name -> commands.matrix.Matrix; `clear all` empties it
        self.rc = 0
        self.r = {}
        self.e = {}
        self.logs = []
        self.cur_lineno = 0
        self.quiet = 0
        self.cwd = cwd or os.getcwd()
        self.start_cwd = self.cwd
        self.path_maps = path_maps
        self.version = None  # explicit language version of the current do-file
        self.release = None  # the release the replayer declares (`ose run --release 13`); None = current layouts
        self.suggest_path_maps = suggest_path_maps
        # decisions §23: `ose run --author-paths resolve` finds an author's missing absolute path under start_cwd.
        self.author_paths = author_paths
        # decisions §23: each local file a resolution reached, with the author path it was reached from; a second,
        # different author path that reaches the same file refuses instead of reading the wrong data.
        self.author_path_claims = {}
        self.transcript = out
        self.macro = MacroExpander(self)
        self.programs = {}
        self.program_calls = []
        self.estimates = {}
        self.tempfiles = set()   # paths handed out by `tempfile` (save prints a not-found note for these)
        self.pause_enabled = False
        self.settings = {"more": "off", "varabbrev": "on", "type": "float", "seed": ""}
        self._width = DEFAULT_WIDTH
        self.capture_depth = 0
        self.capture_rc_unknown = False
        self.input_block = None
        self.loop_depth = 0      # loops open in the running do-file
        self.unsupported = []
        self.preserved = None
        self.by = None
        self.by_rows = None   # bool row mask of the current by-group, for commands that print per group
        self._else_pending = False

    # --- macros and scalar helpers ------------------------------------------
    @property
    def locals(self):
        return self.frames[-1]

    @contextmanager
    def local_scope(self, frame):
        self.frames.append(frame)
        depth, self.loop_depth = self.loop_depth, 0
        try:
            yield
        finally:
            self.frames.pop()
            self.loop_depth = depth

    @property
    def in_program(self):
        return bool(self.program_calls) and self.locals is self.program_calls[-1][1]

    @property
    def rc(self):
        if self._rc is None:
            raise Unsupported("return code of a captured drop of an undefined program")
        return self._rc

    @rc.setter
    def rc(self, value):
        self._rc = value

    def num_to_macro(self, v):
        if isinstance(v, str):
            return v
        if v >= M.SYSMISS:
            return M.missing_label(v)
        if float(v).is_integer() and abs(v) < 1e15:
            return str(int(v))
        s = repr(float(v))
        if "e" in s:
            m, e = s.split("e")
            s = f"{m}e{e[0] if e[0] in '+-' else '+'}{int(e.lstrip('+-')):02d}"
        from .fmt import lead
        return lead(s)

    def eval_scalar_expr(self, text):
        node = X.parse(text.strip())
        ev = X.Evaluator(self)
        ev.scalar = True
        ev.rows = np.array([0]) if self.ds.N else np.array([], dtype=np.int64)
        v = ev.eval(node)
        if isinstance(v, np.ndarray):
            if v.size == 0:
                return M.SYSMISS if v.dtype != object else ""
            v = v[0]
            v = str(v) if isinstance(v, str) else float(v)
        return v

    def extended_function(self, text, *, local_assignment=False):
        from .commands.macrofns import extended
        return extended(self, text, local_assignment=local_assignment)

    def r_results(self):
        if "_unavailable" in self.r:
            raise Unsupported(self.r["_unavailable"])
        return self.r

    def result_value(self, kind, name):
        if kind == "c":
            from .commands.macrofns import cvalue
            return cvalue(self, name)
        d = self.r_results() if kind == "r" else {"e": self.e, "s": {}}[kind]
        if name in d.get("_unpinned", ()):
            raise Unsupported(f"{kind}({name}) is not pinned ({d['_unpinned'][name]})")
        v = d.get(name)
        if v is None:
            return M.SYSMISS
        if isinstance(v, str):
            return v
        if isinstance(v, np.ndarray) or hasattr(v, "cn"):  # a plain array or a named Matrix
            raise StataError("matrix operators that return matrices not allowed in this context", 509)
        return float(v)

    def coef_value(self, kind, inner):
        b = self.e.get("_b")
        if b is None:
            if self.e.get("cmd"):  # an estimation ran but the engine keeps no coefficient vector for it (conjoint)
                raise Unsupported(f"{kind}[] after {self.e['cmd']}: no coefficient vector is kept for it")
            raise StataError("last estimates not found", 301)
        names = self.e.get("_colnames", [])
        key = inner.strip()
        require_identified_coefficients(self.e, (key,))
        if key not in names:
            raise StataError(f"[{key}] not found", 111)
        if key in self.e.get("_unpinned", ()):
            raise Unsupported(f"{kind}[{key}] is not pinned ({self.e['_unpinned'][key]})")
        j = names.index(key)
        if kind in ("_b", "_coef"):
            return float(b[j])
        V = self.e.get("V")
        return float(np.sqrt(V[j, j]))

    # --- output ------------------------------------------------------------
    def out(self, text="", force=False):
        if self.quiet and not force:
            return
        self._emit(text)

    def _emit(self, text):
        for lg in self.logs:
            lg.f.write(text + "\n")
        if self.transcript is not None:
            self.transcript.write(text + "\n")

    def echo(self, line, prefix=". "):
        if self.quiet:
            return
        for k, raw in enumerate(line.raw):
            raw = raw.expandtabs(8)
            prompt = prefix if k == 0 else "> "
            if not raw.strip() and not line.semicolon:
                self._emit(prompt)
            else:
                self._emit_wrapped(prompt + raw)

    def width(self):
        """The printed width of the session in characters."""
        return self._width

    def linesize(self):
        """The legacy CLI width unit, one greater than the printed width."""
        return self.width() + 1

    def set_width(self, width):
        self._width = width

    def _emit_wrapped(self, s):
        width = self.width()
        if len(s) <= width:
            # The echo keeps the physical line's trailing blanks, as typed. Census of 1,771 author logs (11-27,
            # census-walks/echo_trailing_space2.py): 131k echo lines end in a space across ~1,100 logs, 1,488
            # "> " continuations are only blanks wrapped off a full-width line (198 logs). It matters to a reader
            # when the line is exactly the wrap width: a stripped line looks too short to have wrapped
            # (PNRXXK l.62). An empty echo line keeps its prefix: ". " and "> " (a `///` before a blank line).
            t = s.rstrip()
            self._emit(t + " " if t in (".", ">") and s.startswith(t + " ") else s if t else t)
            return
        self._emit(s[:width])
        rest = s[width:]
        while rest:
            chunk = "> " + rest[:width - 2]
            rest = rest[width - 2:]
            self._emit(chunk)

    # --- running -------------------------------------------------------------
    def run_file(self, path, echo=True):
        with open(path, encoding="utf-8", errors="replace") as f:
            text = f.read()
        lines = logical_lines(text)
        tree = build_tree(lines)
        before = self.preserved
        version = self.version
        try:
            self.run_tree(tree, echo=echo)
        except ExitDo:
            pass
        except StataError as e:
            if isinstance(e, Unsupported):
                self.unsupported.append(e.what)
            self.error(e)
            self._emit("")
            self._emit("end of do-file")
            raise
        finally:
            self.version = version
            if self.preserved is not None and self.preserved is not before:
                self.ds = self.preserved  # data preserved in this do-file come back when it ends
                self.preserved = before

    def run_tree(self, items, echo=True):
        from .commands.control import is_branch
        for item in items:
            if isinstance(item, Block) and echo and is_branch(item, frame=True):
                self.run_branch(item)
                self._after_command(item.close)
            elif isinstance(item, Block):
                self.run_block_item(item, echo=echo)
            else:
                if echo:
                    self.echo(item)
                if item.text.strip():
                    self._exec_item(item)
                if echo and not self.quiet and item.text.strip() and getattr(self, "_printed", True):
                    pass
                if echo:
                    self._after_command(item)

    def run_branch(self, block, taken=None):
        """A do-file-level if/else block. Logs echo each line with '. ' as it is read,
        run or not, and nested if/else blocks the same way (51WMNS; census 1,968 blocks
        in 155 logs, none numbered). A loop inside keeps its numbered block echo."""
        from .commands.control import branch_taken, is_branch
        from .commands.frames import frame_scope, is_frame_block
        self.echo(block.head)
        if is_frame_block(block):
            # `frame name {` echoes the same way, its output between the lines
            # (HNPXO1 log l.495-508; census 64 blocks in 6 logs, none numbered,
            # output between the body lines in 59).
            if taken is False:
                self._branch_body(block, False)
            else:
                with frame_scope(self, block):
                    self._branch_body(block, True)
            self.echo(block.close)
            return
        if taken is None:
            taken = branch_taken(self, block)
        self._branch_body(block, taken)
        self.echo(block.close)

    def _branch_body(self, block, taken):
        from .commands.control import is_branch
        for item in block.body:
            if isinstance(item, Block) and is_branch(item, frame=True):
                self.run_branch(item, None if taken else False)
            elif isinstance(item, Block):
                self.run_block_item(item, echo=True, execute=taken)
            else:
                self.echo(item)
                if taken and item.text.strip():
                    self._exec_item(item)

    def _exec_item(self, item):
        self.cur_lineno = item.lineno
        try:
            self.exec_line(item.text)
        except Unsupported as e:
            if e.cmd is None:  # raised before dispatch (macro expansion): name the line's command
                w = re.match(r"\s*([A-Za-z_]\w*)", item.text)
                e.cmd = w.group(1) if w else None
            raise

    def _after_command(self, item):
        # The log shows a blank line after the output of any command that
        # printed something; commands printing nothing are followed by none.
        if self._last_printed and not self.quiet:
            self._emit("")
        self._last_printed = False

    _last_printed = False

    def run_block_item(self, block, *, echo, execute=True):
        program = isinstance(block, ProgramBlock)
        if echo:
            if isinstance(block, InputBlock):
                self.echo(block.head)
            else:
                self.echo_block(block, first=1 if program else 2)
        if execute:
            self.exec_block(block)
            if echo and program:
                self.out()

    def echo_block(self, block, *, first=2):
        if self.quiet:
            return
        self.echo(block.head)
        number = first
        blank = False

        def line(item):
            nonlocal number, blank
            # The prompt after an empty line takes no number. Across 1,771 logs,
            # standalone // and * comments also preceded an unnumbered prompt
            # in 2,410 cases and a numbered prompt in 37. 4,944 loop bodies
            # started at 2, and all 351 program bodies at 1. Numbered blank
            # prompts kept their final space in 7,524 cases and lacked it in 52.
            if blank:
                self.echo(item)
            else:
                self.echo(item, prefix=f"{number:>3}. ")
                number += 1
            raw = "".join(item.raw).strip()
            blank = not raw or (
                not item.semicolon and not item.text and raw.startswith(("//", "*"))
            )

        def walk(items):
            for it in items:
                if isinstance(it, Block):
                    line(it.head)
                    walk(it.body)
                    if it.close is not None:
                        line(it.close)
                else:
                    line(it)
        walk(block.body)
        if block.close is not None:
            line(block.close)

    def exec_block(self, block):
        if isinstance(block, InputBlock):
            previous, self.input_block = self.input_block, block
            try:
                return self._exec_item(block.head)
            finally:
                self.input_block = previous
        if isinstance(block, ProgramBlock):
            from .commands.program import define
            return define(self, block)
        from .commands.control import run_block
        run_block(self, block)

    def exec_line(self, text, expand=True):
        if expand:
            text = self.macro.expand(text)
        text = text.strip()
        if not text:
            return
        self.dispatch(text)

    def dispatch(self, text):
        m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s*(:?)(.*)$", text, re.S)
        if not m:
            if text.startswith("#delimit"):
                return
            if text.lstrip().startswith("!"):
                e = Unsupported("shell escape (the engine never runs other programs)")
                e.cmd = "shell"
                raise e
            raise StataError(f"{text.split()[0]} is not a valid command name", 199)
        word, colon, rest = m.group(1), m.group(2), m.group(3)
        if colon and word not in ("by", "bysort", "bys"):
            rest = ":" + rest
        prefix = lookup_prefix(word)
        if prefix:
            if colon and prefix[1] in ("capture", "quietly", "noisily") and rest[1:].strip():
                rest = rest[1:]  # `quietly: cmd` is the same command as `quietly cmd`
            return prefix[0](self, rest.strip())
        if word != "marginsplot" and type(self.r) is dict:
            # After `estimates clear`, r() refuses every read; this is bookkeeping, not a read.
            self.r.pop("_margins_at", None)
        hit = lookup(word)
        if hit is None and word in self.programs:
            from .commands.program import call
            if colon:
                raise Unsupported("colon syntax on a program call")
            return call(self, word, rest.strip())
        if hit is None:
            # Could be a built-in we lack or a user-written command: we cannot tell, so never continue.
            e = Unsupported(f"command {word}")
            e.cmd = word
            raise e
        minlen, fn, raw = hit
        try:
            fn(self, rest.strip())
        except Unsupported as e:
            if e.cmd is None:
                e.cmd = word
            raise
        except (StataError, ControlFlow):
            raise
        except (KeyboardInterrupt, SystemExit):
            raise
        except Exception as e:  # a bug in the engine: fail loudly, never guess
            raise StataError(f"ose: internal error in {word}: {type(e).__name__}: {e}", 9999)

    def print(self, text=""):
        """Command output. Marks that the command printed something."""
        if self.quiet:
            return
        self._last_printed = True
        self._emit(text)

    def print_wrapped(self, text):
        """Command output longer than the line: wrapped at width() with '> ' continuations, as logs show."""
        if self.quiet:
            return
        self._last_printed = True
        self._emit_wrapped(text)

    def error(self, err):
        self.print(err.msg) if err.msg else None
        self.print(f"r({err.rc});")


# --- prefixes ------------------------------------------------------------------

def exit_under_capture():
    """`exit` unwinding through `capture` (prefix or block): no run shows where it lands, so refuse."""
    e = Unsupported("exit under capture")
    e.cmd = "exit"
    return e


def _capture(it, rest):
    it.quiet += 1
    it.capture_depth += 1
    before, it.capture_rc_unknown = it.capture_rc_unknown, False
    try:
        if rest.strip() == "{":
            raise Unsupported("capture { block on one line")
        it.dispatch(rest)
        it.rc = None if it.capture_rc_unknown else 0
    except Unsupported:
        # Never swallow: the authors' run executed this command; continuing would guess at state.
        raise
    except ExitDo:
        raise exit_under_capture()
    except StataError as e:
        it.rc = e.rc
    finally:
        it.capture_rc_unknown = before
        it.quiet -= 1
        it.capture_depth -= 1


def _quietly(it, rest):
    it.quiet += 1
    try:
        it.dispatch(rest)
    finally:
        it.quiet -= 1


def _noisily(it, rest):
    q = it.quiet
    it.quiet = 0
    try:
        it.dispatch(rest)
    finally:
        it.quiet = q


def _xi(it, rest):
    from .commands.xiprefix import run_xi
    return run_xi(it, rest)


def _by(it, rest, sort=False):
    from .commands.byprefix import run_by
    return run_by(it, rest, sort)


PREFIXES = {
    "capture": (_capture, "capture"), "cap": (_capture, "capture"), "capt": (_capture, "capture"),
    "quietly": (_quietly, "quietly"), "qui": (_quietly, "quietly"), "quietl": (_quietly, "quietly"),
    "noisily": (_noisily, "noisily"), "noi": (_noisily, "noisily"),
    "by": (lambda it, r: _by(it, r, False), "by"),
    "bysort": (lambda it, r: _by(it, r, True), "bysort"), "bys": (lambda it, r: _by(it, r, True), "bysort"),
    "xi": (_xi, "xi"),
}
PREFIX_ABBR = {"capt": (_capture, "capture"), "qui": (_quietly, "quietly"), "noi": (_noisily, "noisily"),
               "bys": (lambda it, r: _by(it, r, True), "bysort")}


def lookup_prefix(word):
    return PREFIXES.get(word) or next(
        (v for k, v in PREFIX_ABBR.items() if word.startswith(k) and v[1].startswith(word)), None
    )


# --- block structure ------------------------------------------------------------

def opens_block(text):
    t = text.rstrip()
    return t.endswith("{") and not t.endswith("${")


def is_program_definition(text):
    words = text.split(None, 2)
    return len(words) >= 2 and words[0] == "program" and words[1] not in {"drop", "list", "dir"}


def is_input_command(text):
    words = iter(text.split())
    for word in words:
        prefix = lookup_prefix(word)
        if not prefix or prefix[1] not in {"capture", "quietly", "noisily"}:
            return word == "input"
    return False


def group_inputs(lines):
    lines = iter(lines)
    for head in lines:
        if not is_input_command(head.text):
            yield head
            continue
        body = []
        for close in lines:
            if close.text == "end":
                yield InputBlock(head, body, close)
                break
            body.append(close)
        else:
            yield InputBlock(head, body, None)


def group_programs(lines):
    lines = iter(lines)
    for head in lines:
        if isinstance(head, InputBlock) or not is_program_definition(head.text):
            yield head
            continue
        body = []
        for close in lines:
            if isinstance(close, InputBlock):
                # Keep source lines for the program's definition echo and deferred build_tree.
                body.append(close.head)
                body.extend(close.body)
                if close.close is not None:
                    body.append(close.close)
            elif close.text.strip() == "end":
                yield ProgramBlock(head, body, close)
                break
            else:
                body.append(close)
        else:
            yield ProgramBlock(head, body, None)


def build_tree(lines):
    """Group input rows, deferred program definitions and braced blocks."""
    root = []
    stack = [(None, root)]
    for ln in group_programs(group_inputs(lines)):
        if isinstance(ln, (ProgramBlock, InputBlock)):
            stack[-1][1].append(ln)
            continue
        t = ln.text.strip()
        if t == "}" or (t.startswith("}") and stack[-1][0] is not None and not t.startswith("}else")
                        and not re.match(r"^\}\s*else", t)):
            if len(stack) == 1:
                root.append(ln)
                continue
            head, body = stack.pop()
            blk = Block(head, body, ln)
            stack[-1][1].append(blk)
            continue
        m = re.match(r"^\}\s*(else.*)$", t)
        if m and len(stack) > 1:
            head, body = stack.pop()
            stack[-1][1].append(Block(head, body, Line(ln.raw, "}", ln.lineno, semicolon=ln.semicolon)))
            nl = Line(ln.raw, m.group(1), ln.lineno, semicolon=ln.semicolon)
            if opens_block(nl.text):
                stack.append((nl, []))
            else:
                stack[-1][1].append(nl)
            continue
        if opens_block(t) and not t.startswith("*"):
            stack.append((ln, []))
            continue
        stack[-1][1].append(ln)
    while len(stack) > 1:
        head, body = stack.pop()
        stack[-1][1].append(Block(head, body, Line([""], "}", 0)))
    return root
