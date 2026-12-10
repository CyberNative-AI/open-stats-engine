"""Case construction: which deposited files the do-file overwrites, and whether it reads them first.

The workspace stages private copies of deposited files, read-only by default. A do-file that saves over a
deposited dataset gets a private writable copy. The replay writes its own bytes into that copy and the cache
file keeps its bytes and mode.

Only the order needs care. For each staged file the do-file writes:

  read-before-write   a possible read precedes the first possible save. If that read runs it uses the
                      deposited bytes, and a later save replaces them in the workspace.
  write-before-read   an unconditional top-level save comes first: every later read sees the replay's own bytes.
                      The deposited file is the authors' output; it is staged so the save finds an existing file,
                      as the authors' run did (their logs print no `not found` note for it).
  write-only          saved, never read.

The order is refused (StagingRefused, before anything is staged) when a staged file is both written and read and
one of those statements has no place in the run order: inside a loop, a braced block or a program, in a nested
do-file, or on a line the two readings of `doread` do not settle. It is also refused when the first possible save
is conditional, a later read could see the authors' output, and no unconditional read establishes the deposit
as an input before that save.

This module reads the do-file only. It changes no estimator, transcript or score. Writes whose target is built from
a macro are not resolved; such a file stays read-only, and a write to it still stops the replay loudly.
"""
import ntpath
import re

import doread

SAVE = {"sa", "sav", "save", "saveold"}
USE = {"u", "us", "use"}
# Commands after which the dataset in memory has no filename (a bare `save` then names no staged file).
NO_FILENAME = {"clear", "sysuse", "webuse", "import", "insheet", "infile", "infix", "input", "odbc"}
# Commands whose argument can be a dataset named without its extension.
FILE_COMMANDS = SAVE | USE | {"merge", "mer", "merg", "append", "app", "appe", "appen", "joinby", "cross",
                              "erase", "describe", "des", "desc", "d", "copy", "confirm"}
PREFIX = re.compile(r"^(cap|capt|captu|captur|capture|qui|quie|quiet|quietl|quietly|n|no|noi|nois|noisi|noisil|"
                    r"noisily)\s*:?\s+")
GUARD = re.compile(r"^(?:if|else)\b", re.IGNORECASE)
QUOTED = re.compile(r'^(?:`"(.*?)"\'|"([^"]*)")')
GUARDED_PART = re.compile(
    QUOTED.pattern.removeprefix("^") + r"|(?<!\S)(?:saveold|save|sav|sa)(?=\s|,|$)",
    re.IGNORECASE,
)
# A file command word inside a one-line if/else, outside quoted expression text (group 3 is the command word).
GUARDED_FILE_COMMAND = re.compile(
    QUOTED.pattern.removeprefix("^") + r"|(?<!\S)("
    + "|".join(sorted(FILE_COMMANDS, key=len, reverse=True)) + r")(?=\s|,|$)",
    re.IGNORECASE,
)


class StagingRefused(ValueError):
    """A staged deposited file is both written and read by the do-file in an order the case builder cannot settle.
    Names the file and the do-file lines."""

    def __init__(self, path, lines, why):
        super().__init__(path, lines, why)
        self.path, self.lines, self.why = path, lines, why

    def __str__(self):
        at = ", ".join(str(n) for n in self.lines)
        return f"staging refused for {self.path}: {self.why} (do-file lines {at})"


def _head(cmd):
    """(command word, rest, conditional) after `capture`/`quietly`/`noisily` prefixes."""
    conditional = False
    while True:
        m = PREFIX.match(cmd)
        if not m:
            break
        conditional = conditional or m.group(1).startswith("cap")
        cmd = cmd[m.end():]
    if GUARD.match(cmd):
        return "guard", cmd, True
    word = re.match(r"[A-Za-z_][A-Za-z0-9_]*", cmd)
    if not word:
        return "", cmd, conditional
    return word.group(0).lower(), cmd[word.end():], conditional


def _first_argument(rest):
    """The file argument of save/use: the text before a top-level comma, after `using` when present.
    Returns (text, literal) or (None, False) when there is none."""
    rest = rest.strip()
    using = re.search(r"(?:^|\s)using\s+", rest)
    if using:
        rest = rest[using.end():]
    m = QUOTED.match(rest)
    if m:
        text = m.group(1) if m.group(1) is not None else m.group(2)
    else:
        text = re.split(r"[\s,]", rest, maxsplit=1)[0] if rest else ""
    if not text:
        return None, False
    return text, not any(c in text for c in "`$'")


def _basename(text):
    name = ntpath.basename(text.replace("/", "\\"))
    return name if ntpath.splitext(name)[1] else name + ".dta"


def _guarded_write(cmd, names, current):
    """Find a possible save after a one-line if/else, skipping quoted expression text."""
    for match in reversed(list(GUARDED_PART.finditer(cmd))):
        if match.group(1) is not None or match.group(2) is not None:
            continue
        arg, literal = _first_argument(cmd[match.end():])
        if arg is None:
            return current
        if literal:
            target = names.target(arg)
            if target is not None:
                return target
    return None


def _guarded_mentions(cmd, names):
    """Staged paths named by a file command embedded in a one-line if/else. Every unquoted file command word counts,
    with the top-level form's literal filename rules applied to the text after it. The engine takes the longest
    prefix that parses as the condition, so the embedded command is not located here; counting every candidate can
    only add read events (and refusals), never hide one."""
    out = set()
    for match in GUARDED_FILE_COMMAND.finditer(cmd):
        if match.group(3) is not None:
            out |= names.mentioned(cmd[match.end():], match.group(3).lower())
    return out


class _Names:
    """Staged deposited files by lower-case basename, and a matcher for mentions in a statement."""

    def __init__(self, paths):
        self.by_base = {}
        for p in paths:
            self.by_base.setdefault(ntpath.basename(p.replace("/", "\\")).lower(), []).append(p)

    def target(self, text):
        """The staged path a literal file argument names, or None. Two staged files with that basename refuse."""
        hits = self.by_base.get(_basename(text).lower(), [])
        if len(hits) > 1:
            raise StagingRefused(hits[0], [], f"{len(hits)} staged files share the basename {_basename(text)!r}")
        return hits[0] if hits else None

    def mentioned(self, cmd, word):
        """Staged paths a statement names: with the extension anywhere, without it only in a file command."""
        out = set()
        for base, paths in self.by_base.items():
            stem, ext = ntpath.splitext(base)
            pattern = re.escape(base) if ext.lower() != ".dta" or word not in FILE_COMMANDS \
                else re.escape(stem) + r"(?:\.dta)?"
            if re.search(r"(?<![\w.\-])" + pattern + r"(?![\w.\-])", cmd, re.IGNORECASE):
                out.update(paths)
        return out


def _events(text, names, start_line):
    """Per statement of one do-file, in run order: (seq, line, path, kind, ordered, conditional).

    kind is "read" or "write". ordered is False when the statement has no place in the run order (not top level, a
    line either reading leaves unknown, or the two readings disagree)."""
    df = doread.DoFile(text)
    staged = {p for ps in names.by_base.values() for p in ps}
    per_reading = []
    for r in df.readings:
        events, current = [], None      # current: the staged path of the dataset in memory, when known
        for seq, (first, last, _mode, kind, cmd, top) in enumerate(r.stmts):
            if kind != "stmt" or not cmd or first + 1 < start_line:
                continue
            ordered = top and all(r.known[first:last + 1])
            word, rest, conditional = _head(cmd)
            written = loaded = None
            if word in SAVE:
                arg, literal = _first_argument(rest)
                if arg is None:
                    written = current if current in staged else None   # a bare save writes the file in memory
                elif literal:
                    written = current = names.target(arg)
                else:
                    current = None
            elif word == "guard":
                written = _guarded_write(rest, names, current)
            elif word in USE:
                arg, literal = _first_argument(rest)
                loaded = current = names.target(arg) if arg and literal and ordered else None
            elif word in NO_FILENAME:
                current = None
            mentioned = names.mentioned(cmd, word)
            if word == "guard":
                mentioned |= _guarded_mentions(rest, names)
            for p in sorted(mentioned):
                if p != written:
                    # A textual mention can flag a possible read, but only a literal use proves the input.
                    events.append((seq, first + 1, p, "read", ordered, conditional or p != loaded))
            if written:
                events.append((seq, first + 1, written, "write", ordered, conditional))
        per_reading.append(events)
    a, b = per_reading
    if a != b:   # the readings place statements differently: every event they disagree on is unordered
        sb, sa = set(b), set(a)
        a = [e if e in sb else e[:4] + (False, e[5]) for e in a] + [e[:4] + (False, e[5]) for e in b if e not in sa]
    return a


def plan(case, paths, read_text):
    """{workspace path: "read-before-write" | "write-before-read" | "write-only"} for staged deposited files the
    do-file writes. paths: every staged workspace path. read_text(path) returns a staged do-file's text.
    Raises StagingRefused on an ambiguous order."""
    data = [p for p in paths if not p.lower().endswith(".do")]
    names = _Names(data)
    events = _events(read_text(case["dofile"]), names, case.get("selection_from") or 1)
    initial = case.get("initial_dataset")
    if initial in data:   # run.py loads it before the first authored statement
        events.insert(0, (-1, 0, initial, "read", True, False))
    for other in paths:   # nested do-files: their statements have no place in the entry file's order
        if other.lower().endswith(".do") and other != case["dofile"]:
            events += [e[:4] + (False, e[5]) for e in _events(read_text(other), names, 1)]
    out = {}
    for p in data:
        mine = [e for e in events if e[2] == p]
        lines = sorted({e[1] for e in mine})
        first_write = min((e for e in mine if e[3] == "write"), key=lambda e: e[0], default=None)
        if first_write is None:
            continue
        reads = [e for e in mine if e[3] == "read"]
        if not reads:
            out[p] = "write-only"
            continue
        if not all(e[4] for e in mine):
            raise StagingRefused(p, lines,
                                 "it is written and read, and a statement naming it is in a loop, block, program or "
                                 "nested do-file, or on a line the do-file reader does not settle")
        prior_reads = [e for e in reads if e[0] < first_write[0]]
        if first_write[5] and len(prior_reads) < len(reads) and all(e[5] for e in prior_reads):
            raise StagingRefused(p, lines,
                                 "the first possible save is conditional, and there is no unconditional read "
                                 "before it, so a later read could see the authors' deposited output")
        out[p] = "read-before-write" if prior_reads else "write-before-read"
    return out
