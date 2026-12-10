"""Parse text logs into command blocks and match them under docs/matching-rules.md.

Rules version is MATCH_RULES_VERSION; change it only with a dated entry in
docs/matching-rules.md.
"""
import difflib
import hashlib
import os
import re

import doread

MATCH_RULES_VERSION = "2026-11-24.46+45+42"

# Rules section 8. The wording table is data shared with the independent held-out scorer; both read the same file.
# A release ships a snapshot at harness/wording-table.tsv; OSE_WORDING_TABLE points elsewhere.
WORDING_TABLE = os.environ.get("OSE_WORDING_TABLE") or os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                                    "wording-table.tsv")
if not os.path.exists(WORDING_TABLE):
    raise FileNotFoundError(f"wording table not found at {WORDING_TABLE}: set OSE_WORDING_TABLE (matching rules section 8)")
TEMPFILE = re.compile(r"(?:[A-Za-z]:)?[/\\]\S*?(?:St\d+\.\d+|S_\d+\.\d+|ST_\w+\.tmp|ose\w+\.tmp|__\w+\.tmp)\b")


def _parse_context(entry_id, text):
    """Column 5 of the wording table (rules .34): None for no condition, else (kind, regex or None)."""
    text = text.strip()
    if not text:
        return None
    if text == "above=nostub":
        return ("nostub", None)
    if text.startswith("above=stub:") and len(text) > len("above=stub:"):
        return ("stub", re.compile(text[len("above=stub:"):]))
    raise ValueError(f"wording table entry {entry_id}: unreadable context {text!r}")


def _load_wording(path):
    rows, context = [], {}
    with open(path, encoding="utf-8") as f:
        raw = f.read()
    for ln in raw.splitlines():
        if not ln.strip() or ln.startswith("#"):
            continue
        parts = ln.split("\t")
        rows.append((parts[0], re.compile(parts[1]), parts[2]))
        cond = _parse_context(parts[0], parts[4]) if len(parts) > 4 else None
        if cond is not None:
            context[parts[0]] = cond
    return rows, context, hashlib.sha256(raw.encode()).hexdigest()


WORDING, WORDING_CONTEXT, WORDING_HASH = _load_wording(WORDING_TABLE)


def tempfile_placeholder(line):
    """8.1: a tempfile path becomes <TEMPFILE> on both sides, in headline and strict."""
    return TEMPFILE.sub("<TEMPFILE>", line)


def _stub_label(line, above):
    """(.34) The label of `above` when it is a blank-stub row for `line`: only spaces before its first `|`, that `|` in the
    column of the first `|` of `line`, and something after it. None otherwise (no line above included)."""
    if above is None:
        return None
    col = line.find("|")
    if col < 0 or above.find("|") != col or above[:col].strip(" "):
        return None
    return above[col + 1:].strip(" \t\r\n\f\v") or None


def _context_holds(cond, line, above):
    kind, rx = cond
    label = _stub_label(line, above)
    return (label is not None and rx.fullmatch(label) is not None) if kind == "stub" else label is None


def reword(line, above=None):
    """8.2: the wording table, headline comparison only. `above` is the previous output line of the same side, as it
    was printed (None for the first line): the table's context column reads it (.34)."""
    raw = line
    for _id, rx, rep in WORDING:
        cond = WORDING_CONTEXT.get(_id)
        if cond is not None and not _context_holds(cond, raw, above):
            continue
        line = rx.sub(rep, line)
    return line

HEADER_KEYS = ("name:", "log:", "log type:", "opened on:", "closed on:")
NUM = re.compile(r"^[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)?(?:\.\d+)?(?:e[-+]\d+)?$")


class Block:
    """One echoed command and its output.

    `segs` are the log lines of the echo: the ". " line and its "> " lines, prefixes included. `key` is the raw echo
    with the "> " lines appended (alignment and evidence). Section 1 (.13): the scorer does not work out where the
    do-file's physical lines ended or which delimiter mode was in force. It reads an echo only when every reading
    gives the same answer (echo_kind): "blank", "directive" and "comment" are not counted; "plain" is counted and
    may earn credit, with `code` its command; anything else is "unread".

    An unread block is counted, never excluded, never joined (8.1) and never credited (section 3, AMBIGUOUS).
    """
    __slots__ = ("cmd", "key", "code", "kind", "out", "plain", "lineno", "segs", "read", "sess", "raw", "wdir")

    def __init__(self, segs, out, lineno):
        segs = segs if isinstance(segs, list) else [". " + segs]
        self.segs = segs
        self.cmd = "".join(s[2:] for s in segs)
        self.key = normkey(self.cmd)
        self.out = out
        self.plain = out
        self.lineno = lineno
        self.kind, self.code = echo_kind([s[2:] for s in segs])
        self.sess = 0  # recorded session of the log (rule 7a); _echo_blocks sets it
        self.read = None  # "dofile" when section 1 (.15) read the echo from the case's do-file
        self.raw = out  # the output lines before clean_out (.38 rewrites export notes from them)
        self.wdir = None  # .38: the witnessed directory of an expected `graph export` block (match_logs sets it)

    @property
    def ambiguous(self):
        return self.kind == "unread"

    @property
    def is_comment(self):
        return self.kind in ("blank", "directive", "comment")

    @property
    def is_logcmd(self):
        return bool(LOGCMD.match(_cmd_body(self.code)))

    @property
    def not_counted(self):
        return bool(NOT_COUNTED.match(self.code))

    @property
    def volatile(self):
        return volatile(self.code) if self.code else None

    @property
    def save_code(self):
        """The command text for the 8.1 save gate; empty (no join) unless the echo is plain."""
        return self.code


# A log line with any capture/quietly/noisily prefixes is a logging line, not counted (.11); read on _cmd_body.
LOGCMD = re.compile(r"^log\s+(using|close|off|on)\b")
DIRECTIVE = re.compile(r"^#\s*d(?:e(?:l(?:i(?:m(?:i(?:t)?)?)?)?)?)?\s+(?:;|cr)$")
MAX_ECHO_LINES = 8


def _rule_kind(code):
    """Everything section 1 and 8.1 read from a command's text."""
    return (code == "", bool(LOGCMD.match(_cmd_body(code))), bool(NOT_COUNTED.match(code)), volatile(code),
            is_save_cmd(code))


def _one_line_code(t):
    """Rules 4b and 4c: the command before a single trailing comment on a one-line echo with no quotes and no ";",
    else None."""
    if any(q in t for q in "\"`;") or t.startswith(("*", "#")):
        return None
    if t.count("/*") == 1 and t.count("*/") == 1 and t.endswith("*/") and "//" not in t:
        code = t[:t.index("/*")].strip()
    elif "/*" not in t and "*/" not in t and t.count("//") == 1 and t[t.index("//") - 1:t.index("//")] in (" ", "\t"):
        code = t[:t.index("//")].strip()
    else:
        return None
    return code or None


def echo_kind(texts):
    """Section 1 (.13). `texts` are the echo's log lines without their ". " and "> " prefixes. Returns (kind, code):
    kind is "blank", "directive", "comment", "plain" or "unread"; code is the command for "plain", else "".

    A "> " line is either a wrap of one do-file line or the next do-file line, and the log may be in CR or
    #delimit ; mode (a log can open after a #delimit). The rules below hold under every one of those readings."""
    n, t = len(texts), "".join(texts).strip()
    if not t:
        return "blank", ""
    if n == 1 and (DIRECTIVE.match(normkey(t)) or doread.GLUED.match(normkey(t))):
        return "directive", ""
    block, semi_inside = "/*" in t or "*/" in t, ";" in t[:-1]
    if t.startswith("*") and not t.startswith("*/") and not block and "///" not in t and not semi_inside:
        return "comment", ""
    if n == 1 and t.startswith("//") and not block and not semi_inside:
        return "comment", ""
    if t.startswith("/*") and t.endswith("*/") and t.count("/*") == 1 and t.count("*/") == 1 and "//" not in t \
            and ";" not in t and len(t) >= 4:
        return "comment", ""
    if n == 1:
        code = _one_line_code(t)
        if code is not None:
            return "plain", normkey(code)
    if block or "//" in t or t.startswith(("*", "#")) or ";" in t or n > MAX_ECHO_LINES:
        return "unread", ""
    # Rule 4a (.14): no comment marker and no ";". A ";" anywhere is unread: a closing ";" is part of the command in
    # CR mode and a terminator in ";" mode. With no ";", the echo was not in ";" mode (an unclosed statement runs into
    # the next do-file line, echoed with "> " in this echo), except at the end of a do-file, which parse_log rules
    # out (rule 7). So each "> " is a wrap and the command is the join with nothing added. The check below can
    # only take credit away: it guards against a log whose wrap lines lost their trailing blanks.
    kinds = set()
    for mask in range(1 << (n - 1)):
        joined = texts[0] + "".join((" " if mask >> k & 1 else "") + texts[k + 1] for k in range(n - 1))
        kinds.add(_rule_kind(normkey(joined)))
        if len(kinds) > 1:
            return "unread", ""
    code = normkey(t)
    return ("plain", code) if code else ("unread", "")


def normkey(cmd):
    return re.sub(r"\s+", " ", cmd).strip()


# Section 2 (.45): the fixed vocabulary of a coefficient-table title row. A narrow console can break one of these words;
# the piece before the break is padded with blanks to the width, so the plain join would read two tokens.
TITLE_WORDS = frozenset(("Coef.", "Std.", "Err.", "Conf.", "Interval]", "[95%", "P>|t|", "P>|z|", "Coefficient",
                         "std.", "err.", "conf.", "interval]"))


def join_output_wrap(prev, cont):
    """Section 2 (.28, .45). `cont` (a "> " line without its prefix) is the rest of the output line `prev`: joined
    with nothing added, except that when the last token of `prev` and the first token of `cont` are each outside
    TITLE_WORDS and their concatenation is inside it, the blanks at the join are dropped. Only blanks go."""
    a, b = prev.rstrip(), cont.lstrip()
    if a and b:
        ta, tb = a.split()[-1], b.split()[0]
        if ta not in TITLE_WORDS and tb not in TITLE_WORDS and ta + tb in TITLE_WORDS:
            return a + b
    return prev + cont


def unwrap(lines):
    """Join "> " lines to the line before. Returns (texts, segs): texts as rules section 2 reads the log (each line
    with its "> " lines appended), and for an echoed command (". " line) the list of its log lines, else None.
    Output text is never altered beyond the join and the .45 title-word blanks (output lines only)."""
    texts, segs = [], []
    for ln in lines:
        if ln.startswith("> ") and texts:
            texts[-1] = texts[-1] + ln[2:] if segs[-1] is not None else join_output_wrap(texts[-1], ln[2:])
            if segs[-1] is not None:
                segs[-1].append(ln)
        else:
            texts.append(ln)
            segs.append([ln] if (ln == "." or ln.startswith(". ")) else None)
    return texts, segs


def _header_keep(lines):
    """Indices of lines outside log open/close header blocks and their dashed rules."""
    keep = []
    i = 0
    n = len(lines)
    while i < n:
        ln = lines[i]
        s = ln.strip()
        if re.match(r"^-{60,}$", s) and i + 1 < n and lines[i + 1].strip().startswith("name:"):
            i += 1
            continue
        if s.startswith("name:") and i + 1 < n and lines[i + 1].strip().startswith("log:"):
            j = i
            while j < n and any(lines[j].strip().startswith(k) for k in HEADER_KEYS):
                j += 1
            if j < n and re.match(r"^-{60,}$", lines[j].strip()):
                j += 1
            i = j
            continue
        keep.append(i)
        i += 1
    return keep


def strip_headers(lines):
    """Drop log open/close header blocks and their dashed rules."""
    return [lines[i] for i in _header_keep(lines)]


def parse_log(text, dofile=None, save_progs=frozenset()):
    """Blocks of a log (section 1); each echo is read on its own (Block, echo_kind). With `dofile` (a
    doread.DoFile that passed the .15 order check), an echo left unread is read from the do-file. `save_progs` is
    the set of program names 8.1 (.36) treats like a save command (save_programs of the case's do-file)."""
    return _parse(text, dofile, save_progs=save_progs)[0]


def _parse(text, dofile=None, record=False, save_progs=frozenset()):
    """parse_log, and with record=True the CLI's stop record (section 3, .23); see _echo_blocks_r.
    Returns (blocks, record_text or None, owner)."""
    blocks, rec, owner = _echo_blocks_r(text, record)
    if dofile is not None:
        read_from_dofile(blocks, dofile)
    for b in blocks:
        b.plain = clean_out(b.out)
        b.out = clean_out(b.out, b.save_code, save_progs)
    return blocks, rec, owner


def read_from_dofile(blocks, dofile):
    """Section 1 (.15): an echo the points before do not read, the last-statement rule included, is read from the
    case's do-file when it has one reading there (doread.DoFile.read). It is then classed as a plain echo is."""
    for b in blocks:
        if b.kind != "unread":
            continue
        got = dofile.read([s[2:] for s in b.segs])
        if got is None:
            continue
        kind, _mode, cmd = got
        b.read = "dofile"
        if kind == "directive":
            b.kind, b.code = "directive", ""
        elif kind == "comment" or not normkey(cmd):
            b.kind, b.code = "comment", ""
        else:
            b.kind, b.code = "plain", normkey(cmd)


DELIMIT_LINE = re.compile(r"^\s*#\s*d")


def dofile_applies(expected_text, dofile):
    """Section 1 (.15), the order condition: the do-file is read for a case only when every counted echo of its
    expected log that the points before read as plain has a place in the do-file, each after the one before. `log`
    lines and the not-counted settings are left out: authors often type them at the prompt around the run.
    .37: before the first such echo that has a place, a run of echoes without a place is allowed when each is one
    line and no `#delimit` line precedes the first placed echo; from the first placed echo on, the check is the same.
    .39: the walk also covers the multi-line echoes the points before leave unread, in log order. One that has no place
    anywhere stays unread for its own row and is left out of the walk; one that has places needs one after the place of
    the echo before it, else the case fails. A one-line unread echo stays outside the walk."""
    blocks = _echo_blocks(expected_text)
    counted = [b for b in blocks if not b.is_logcmd and not b.not_counted and
               (b.kind == "plain" or (b.kind == "unread" and len(b.segs) > 1 and dofile.places([s[2:] for s in b.segs])))]
    echoes = [[s[2:] for s in b.segs] for b in counted]
    first = next((k for k, pieces in enumerate(echoes) if dofile.places(pieces)), None)
    if first:
        if any(len(pieces) != 1 for pieces in echoes[:first]):
            return False
        if any(DELIMIT_LINE.match(s[2:]) for b in blocks if b.lineno < counted[first].lineno for s in b.segs):
            return False
        echoes = echoes[first:]
    return dofile.in_order(echoes)


def _echo_blocks(text):
    return _echo_blocks_r(text)[0]


def _echo_blocks_r(text, record=False):
    """The echo blocks of a log, and with record=True the CLI's stop record (section 3, .23). The record is found by
    its position: the transcript's last non-blank physical line, when it has the stop-line shape. It is taken out of
    the output, so it is never compared, and its owner is returned: the index of the block whose output it ends, or
    None when it falls where section 1 assigns output to no block (after a new log header, before the next echo). An
    "end of do-file" line directly before it, in the same block, is the engine's footer and is taken out too. A line
    with the same text anywhere else is ordinary output. Returns (blocks, record_text or None, owner)."""
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    phys = [ln for ln in lines if ln.strip()]
    texts, segs = unwrap(lines)
    keep = _header_keep(texts)
    # Rule 7a (.17): a header or footer block removed between two kept lines is a session boundary. The log can hold
    # more than one recorded session (a log closed and opened again, with append); the next session's first echo says
    # nothing about whether the previous one's last statement had a next do-file line.
    cut = {pos for pos in range(1, len(keep)) if keep[pos] > keep[pos - 1] + 1}
    texts, segs = [texts[i] for i in keep], [segs[i] for i in keep]
    # Rule 7b (.19): output after a boundary and before the new session's first echo belongs to no block, as output
    # before a log's first echo does; it never joins the previous session's last block.
    rec = None
    if record and phys and STOP_RE.match(phys[-1]):
        rec = max(p for p, t in enumerate(texts) if t.strip())
        assert texts[rec] == phys[-1] and segs[rec] is None, "the stop record is the last physical line"
    owner, footer = None, None
    blocks, ends, sess, held = [], set(), 0, False
    for no, (ln, sg) in enumerate(zip(texts, segs), 1):
        if no - 1 in cut:
            sess += 1
            held = True
            if blocks:
                ends.add(len(blocks) - 1)
        if no - 1 == rec:
            owner = len(blocks) - 1 if blocks and not held else None
            continue
        if sg is not None:
            blocks.append(Block(sg, [], no))
            blocks[-1].sess = sess
            held = False
        elif blocks and not held:
            if rec is not None and no == rec and ln.strip() == "end of do-file" and rec not in cut:
                footer = (len(blocks) - 1, len(blocks[-1].out))
            blocks[-1].out.append(ln)
    # Rule 7 (.14): an echo read as plain is unread when it can be the last statement of a do-file: an "end of
    # do-file" line in its output, no echo after it, a session boundary before the next echo (7a, .17), or a
    # #delimit directive next. With no ";" it was in CR mode only
    # because a ";"-mode statement would have run into the next do-file line; here there may be no next line, and
    # the log cannot show whether the unclosed text ran. A log line or a session setting stays not counted: it is
    # not counted whether or not it ran.
    # A blank echo (an empty prompt) is not a statement and does not count as an echo after it; logs print
    # "end of do-file" after the empty prompt that follows a do-file's last statement, so its output is read too.
    for k, b in enumerate(blocks):
        if b.kind != "plain" or b.is_logcmd or b.not_counted:
            continue
        j = k + 1
        while j < len(blocks) and blocks[j].kind == "blank":
            j += 1
        tail = [ln for c in blocks[k:j] for ln in c.out]
        boundary = any(m in ends for m in range(k, j))
        if j == len(blocks) or boundary or blocks[j].kind == "directive" \
                or any(ln.strip() == "end of do-file" for ln in tail):
            b.kind, b.code = "unread", ""
    # The engine's footer before its stop record goes with the record. Rule 7 above has read it, as before .23.
    if footer is not None and footer[0] == owner:
        del blocks[owner].out[footer[1]]
    return blocks, (texts[rec] if rec is not None else None), owner


SAVE_NOTE = re.compile(r"^(?:\(file (?P<a>\S+) not found\)|file (?P<b>\S+) saved(?: as \.dta format)?)$")


def _is_save_note(text):
    m = SAVE_NOTE.match(text)
    return bool(m) and bool(TEMPFILE.fullmatch(m.group("a") or m.group("b")))


def join_tempfile_notes(lines):
    """8.1 (.6, narrowed in .7 and .8): only the two witnessed save notes on a tempfile path are joined across their
    wrap: "(file <tempfile> not found)" and "file <tempfile> saved[ as .dta format]". A line that starts one of
    these notes is joined with the following lines indented exactly four spaces only when the joined text is
    exactly one complete note (at most two continuation lines; the longer complete note wins). Any other line is
    never joined. Where the note wraps depends on the machine's path length. Callers apply this to the output
    of a save command only (clean_out); other commands' output keeps every line as printed."""
    out = []
    i, n = 0, len(lines)
    while i < n:
        k = _note_wrap(lines, i)
        if k:
            out.append(" ".join([lines[i].rstrip()] + [lines[i + j].strip() for j in range(1, k + 1)]))
            i += k + 1
        else:
            out.append(lines[i])
            i += 1
    return out


def _note_wrap(lines, i):
    """Number of continuation lines (2 or 1) that complete a wrapped save note starting at lines[i], else 0.
    Both lengths are tried and the longer complete note wins, so "file <t>" / "    saved" / "    as .dta format"
    joins all three lines instead of stopping at the shorter complete note."""
    first = lines[i].rstrip()
    if not re.match(r"^\(?file \S", first) or not TEMPFILE.search(first):
        return 0
    cont = []
    for k in (1, 2):
        if i + k >= len(lines) or not re.match(r"^    \S", lines[i + k]):
            break
        cont.append(lines[i + k].strip())
    for k in range(len(cont), 0, -1):
        if _is_save_note(" ".join([first] + cont[:k])):
            return k
    return 0


SAVE_CMD = re.compile(r"^sa(?:v|ve)?(?=\s|,|$)")


def is_save_cmd(code):
    """True for a save command (abbreviations sa, sav, save), after capture/quietly/noisily prefixes.
    `code` is the command with comments removed (command_code)."""
    return bool(SAVE_CMD.match(_cmd_body(code)))


# Rules 8.5 (.27): the missing-file note before a write note is optional. It records the directory before the run
# (a fresh replay directory has no output files, the authors' had earlier ones), not the release or the engine.
# Only the write-note classes whose two forms the open list shows within one release are listed; `file NAME saved as
# .dta format` is left out (one form only).
NOTFOUND_NOTE = re.compile(r"^\((?:note: )?file (?P<n>.+) not found\)$")
WRITE_NOTES = (
    re.compile(r"^\(output written to (?P<n>.+)\)$"),
    re.compile(r"^file (?P<n>.+) saved$"),
    re.compile(r"^\(file (?P<n>.+) saved\)$"),
    re.compile(r"^file (?P<n>.+) saved as (?!\.dta format$)\S.* format$"),
    re.compile(r"^\(file (?P<n>.+) written in .+ format\)$"),
)


def _write_note_name(line):
    for rx in WRITE_NOTES:
        m = rx.match(line)
        if m:
            return m.group("n")
    return None


# Rules 8.9 (.41): a save note on the authors' own path. In save output (the 8.1 gate) a note whose NAME
# is an absolute path is joined across its wrap; then a note pair at the same position compares NAME by the engine's
# components below its run directory (save_note_names).
ABS_NAME = re.compile(r"^(?:[A-Za-z]:[\\/]|\\\\|/)")
NOTE_START = re.compile(r"^(?:\((?:note: )?file \S|file \S|\(output written to \S)")


def _path_note(text):
    """(class, NAME) when `text` is exactly one 8.9 note: the missing-file line ("nf") or a write-note class of 8.5
    (its index). Else None."""
    m = NOTFOUND_NOTE.match(text)
    if m:
        return "nf", m.group("n")
    for k, rx in enumerate(WRITE_NOTES):
        m = rx.match(text)
        if m:
            return k, m.group("n")
    return None


def _path_note_wrap(lines, i):
    """8.9: number of continuation lines (2 or 1) that complete a wrapped note on an absolute NAME starting at
    lines[i], else 0. The longer complete note wins, as in 8.1."""
    first = lines[i].rstrip()
    if not NOTE_START.match(first):
        return 0
    cont = []
    for k in (1, 2):
        if i + k >= len(lines) or not re.match(r"^    \S", lines[i + k]):
            break
        cont.append(lines[i + k].strip())
    for k in range(len(cont), 0, -1):
        n = _path_note(" ".join([first] + cont[:k]))
        if n and ABS_NAME.match(n[1]):
            return k
    return 0


def join_path_notes(lines):
    """8.9: join each wrapped note whose NAME is an absolute path (the missing-file line and the five 8.5 write-note
    classes). Callers apply it to save output only (clean_out), after the 8.1 tempfile join."""
    out = []
    i, n = 0, len(lines)
    while i < n:
        k = _path_note_wrap(lines, i)
        if k:
            out.append(" ".join([lines[i].rstrip()] + [lines[i + j].strip() for j in range(1, k + 1)]))
            i += k + 1
        else:
            out.append(lines[i])
            i += 1
    return out


def _components(path):
    return [c for c in re.split(r"[\\/]+", path) if c]


def save_note_names(eo, ao, run_cwd):
    """8.9: (eo, ao) with the NAMEs of each same-position note pair of one class set to `<RUNDIR>/R` on both sides,
    where R is the engine's NAME below `run_cwd` and the authors' absolute NAME ends with R (by components, as printed,
    with at least one more component). Lines are otherwise unchanged; outputs of different length are returned as is."""
    if not run_cwd or len(eo) != len(ao):
        return eo, ao
    base = _components(run_cwd)
    e2, a2 = list(eo), list(ao)
    for i, (x, y) in enumerate(zip(eo, ao)):
        nx, ny = _path_note(x), _path_note(y)
        if not nx or not ny or nx[0] != ny[0] or not ABS_NAME.match(nx[1]) or not ny[1].startswith("/"):
            continue
        cy, cx = _components(ny[1]), _components(nx[1])
        r = cy[len(base):]
        if cy[:len(base)] != base or not r or len(cx) <= len(r) or cx[-len(r):] != r:
            continue
        rep = "<RUNDIR>/" + "/".join(r)
        e2[i], a2[i] = x.replace(nx[1], rep, 1), y.replace(ny[1], rep, 1)
    return e2, a2


def drop_optional_notfound(lines, rename=None):
    """8.5: a line `(file NAME not found)` or `(note: file NAME not found)` directly followed (no line between) by a
    write note of a listed class for the same NAME is dropped. Any other missing-file line stays as printed.
    `rename` (.38) maps a name to the name compared; it only decides the drop, a kept line is unchanged."""
    ren = rename or (lambda n: n)
    out = []
    for i, ln in enumerate(lines):
        m = NOTFOUND_NOTE.match(ln)
        if m and i + 1 < len(lines):
            nxt = _write_note_name(lines[i + 1])
            if nxt is not None and ren(nxt) == ren(m.group("n")):
                continue
        out.append(ln)
    return out


# Rules 8.8 (.38): graph-export write notes compared relative to each run's witnessed directory (R-rel).
EXPORT_CMD = re.compile(r"^(?:gr|gra|grap|graph)\s+(?:ex|exp|expo|expor|export)\b\s*(?:\"([^\"]*)\"|([^\s,\"]+))")
CD_CMD = re.compile(r"^(?:cd|chdir|pwd)\b")
EXPORT_NOTES = (re.compile(r"^(?P<a>file )(?P<p>.+)(?P<b> saved as \S+ format)$"),
                re.compile(r"^(?P<a>\(file )(?P<p>.+)(?P<b> written in \S+ format\))$"))


def export_arg(code):
    """The file argument of a `graph export` command (capture/quietly/noisily prefixes allowed), else None."""
    m = EXPORT_CMD.match(_cmd_body(code or ""))
    if not m:
        return None
    return m.group(1) if m.group(1) is not None else m.group(2)


def _arg_ok(a):
    return bool(a) and not re.search(r"[`$']", a) and not DIR_LINE.match(a) and not a.startswith("~")


def rel_path(p, base, arg):
    """R-rel (8.8): R when `p` = `base` + separator + R, R has no empty, `.` or `..` part and R is the command's file
    argument `arg`, or `arg` + `.` + one extension when its last part has none; else None."""
    if not base or not _arg_ok(arg):
        return None
    root = base.rstrip("/\\")
    for sep in ("/", "\\"):
        if p.startswith(root + sep) and ("\\" in base) == (sep == "\\"):
            r = p[len(root) + 1:]
            if not r or any(x in ("", ".", "..") for x in re.split(r"[\\/]", r)):
                return None
            if r == arg:
                return r
            tail = re.split(r"[\\/]", arg)[-1]
            ext = r[len(arg) + 1:]
            if "." not in tail and r.startswith(arg + ".") and ext and not re.search(r"[\\/]", ext):
                return r
            return None
    return None


class _View:
    __slots__ = ("out", "plain")

    def __init__(self, out):
        self.out = self.plain = out


def export_view(b, base):
    """The output of a `graph export` block with its two write notes' paths rewritten by R-rel against `base`, and the
    8.5 drop decided on the rewritten names. None when the block is not an export or `base` is unknown."""
    arg = export_arg(b.code or b.key)
    if arg is None or not base:
        return None
    lines = []
    for ln in drop_timing_run([x.rstrip() for x in b.raw]):  # .29, as clean_out
        for rx in EXPORT_NOTES:
            m = rx.match(ln)
            if m:
                r = rel_path(m.group("p"), base, arg)
                if r is not None:
                    ln = m.group("a") + r + m.group("b")
                break
        lines.append(ln)
    out = drop_optional_notfound(lines, lambda n: rel_path(n, base, arg) or n)
    while out and out[-1] == "":
        out.pop()
    while out and out[0] == "":
        out.pop(0)
    return _View(out)


def witness_dirs(blocks):
    """.38: set `wdir` on every `graph export` block: the one absolute directory printed by the last `cd`, `chdir` or
    `pwd` block before it in the same recorded session (a block with exactly one non-blank output line, shaped as an
    absolute directory); None when there is none."""
    w = None
    for b in blocks:
        code = _cmd_body(b.code or b.key)
        if CD_CMD.match(code):
            nb = [x.strip() for x in b.out if x.strip()]
            if len(nb) == 1 and DIR_LINE.match(nb[0]):
                w = (nb[0], b.sess)
        elif export_arg(code) is not None:
            b.wdir = w[0] if w and w[1] == b.sess else None


def rel_cmp(exp, act, run_cwd, strict=False, plain=False):
    """Compare two aligned blocks; for `graph export` blocks, literal first, then the rewritten notes (.38)."""
    res = out_cmp(exp, act, strict, plain)
    if res[0]:
        return res
    ve, va = export_view(exp, exp.wdir), export_view(act, run_cwd)
    if ve is None and va is None:
        return res
    return lines_cmp((ve or exp).plain if plain else (ve or exp).out, (va or act).plain if plain else (va or act).out,
                     strict)


# Rules 8.1 (.36): the save-note join also applies in the output of a plain call to a program that the case's own
# do-file defines with `program define` and whose body holds a plain `save` and no display command.
PROGRAM_DEF = re.compile(r"^(?:(?:cap|capt|captu|captur|capture|qui|quie|quiet|quietl|quietly|n|no|noi|nois|noisi|"
                         r"noisil|noisily)\s+)*pr(?:ogram|ogra|ogr|og|o)?\s+(?:de(?:fine|fin|fi|f)?\s+)?"
                         r"(?P<n>[A-Za-z_]\w*)(?=\s|,|$)")
PROGRAM_END = re.compile(r"^end$")
DISPLAY_WORD = re.compile(r"(?<![\w.])(?:di|dis|disp|displ|displa|display)(?!\w)")
CALL_NAME = re.compile(r"^(?P<n>[A-Za-z_]\w*)(?=\s|,|$)")


def _strip_line_comment(line):
    """A do-file line without its full-line `*` comment or its trailing ` //` comment (not `///`)."""
    s = line.strip()
    if s.startswith("*"):
        return ""
    m = re.search(r"(?:^|\s)//(?!/)", s)
    return s[:m.start()].strip() if m else s


def save_programs(dofile_text):
    """Rules 8.1 (.36): the names of the programs defined in the do-file with `program define` whose body holds a plain
    `save` command (sa/sav/save after capture/quietly/noisily; a line with `///`, `/*`, `*/` or `;` is not plain) and
    holds no `display`/`di` word anywhere (any prefix form, in a string or not; a comment is not read). A name
    defined more than once qualifies only when every definition does. A body with a block comment, `#delimit` or no
    closing `end` line never qualifies. Programs from ado files are not seen."""
    verdict, cur, body = {}, None, []
    for raw in (dofile_text or "").splitlines():
        s = normkey(_strip_line_comment(raw))
        if cur is None:
            m = PROGRAM_DEF.match(s)
            if m and m.group("n") not in ("drop", "dir", "list"):
                cur, body = m.group("n"), []
            continue
        if PROGRAM_END.match(s):
            ok = _program_body_saves(body)
            verdict[cur] = verdict.get(cur, True) and ok
            cur = None
        else:
            body.append(raw)
    if cur is not None:
        verdict[cur] = False
    return frozenset(n for n, ok in verdict.items() if ok)


def _program_body_saves(body):
    text = "\n".join(body)
    if "/*" in text or "*/" in text or re.search(r"(?m)^\s*#\s*d", text):
        return False
    code = [_strip_line_comment(ln) for ln in body]
    if DISPLAY_WORD.search(" ".join(code)):
        return False
    return any(c and not any(t in c for t in ("///", ";")) and is_save_cmd(normkey(c)) for c in code)


def calls_save_program(code, progs):
    """True when the plain echo `code` is a call (first word, after capture/quietly/noisily) to a program in `progs`."""
    if not code or not progs:
        return False
    m = CALL_NAME.match(_cmd_body(code))
    return bool(m) and m.group("n") in progs


# Section 6 (.29): with `set rmsg on` a command's output ends with `r; t=<seconds> <clock time>`, which is clock
# output. Shape after trimming blanks at both ends: 2 or 3 decimals of seconds, a 1- or 2-digit hour.
TIMING_LINE = re.compile(r"^r; t=\d+\.\d{2,3} \d{1,2}:\d{2}:\d{2}$")


def drop_timing_run(out):
    """(.29) The output without the run of timing lines at its end. Blank lines between the lines of the run do not end
    it (`if cond cmd` ends with two); a timing-shaped line earlier in the output stays. Applies to both sides."""
    k = len(out)
    while k and not out[k - 1].strip():
        k -= 1
    if not k or not TIMING_LINE.match(out[k - 1].strip()):
        return out
    while k and (not out[k - 1].strip() or TIMING_LINE.match(out[k - 1].strip())):
        k -= 1
    return out[:k]


# Section 6 (.44): the estimating-equation solver trace `Iteration k:   EE criterion =  x` that `teffects ipw|aipw`
# (and `mediate`) print before their table. A converged trace holds residuals at machine precision whose digits no
# method predicts, so the engine prints none. Shape after trimming blanks at both ends.
EE_TRACE_LINE = re.compile(r"^Iteration (\d+):\s+EE criterion\s*=\s*(\S+)$")
EE_CONVERGED = 1e-10


def has_ee_line(out):
    """(.44) True when any line of the output has the trace-line shape, wherever it is."""
    return any(EE_TRACE_LINE.match(ln.strip()) for ln in out)


def drop_ee_trace(out):
    """(.44) The expected output without its leading converged trace and the one blank line after it.

    Leading: before it only blank lines. The run is `Iteration 0`, `Iteration 1`, ... with no gap, every value a
    number from 0 to EE_CONVERGED, and it is followed by exactly one blank line and then a non-blank line. Anything
    else (a value above the bound or unreadable, a missing blank, two blanks, a trace that ends the output, a trace
    after other output) returns the output unchanged, so it is compared as printed. The caller applies this to the
    expected side only, and only when the aligned actual block prints no trace-shaped line."""
    k = 0
    while k < len(out) and not out[k].strip():
        k += 1
    i, n = k, 0
    while i < len(out):
        m = EE_TRACE_LINE.match(out[i].strip())
        if not m:
            break
        if int(m.group(1)) != n:
            return out
        try:
            v = float(m.group(2))
        except ValueError:
            return out
        if not 0 <= v <= EE_CONVERGED:  # NaN fails too
            return out
        n, i = n + 1, i + 1
    if n and i + 1 < len(out) and not out[i].strip() and out[i + 1].strip():
        return out[:k] + out[i + 1:]
    return out


def clean_out(lines, code="", save_progs=frozenset()):
    out = drop_timing_run([ln.rstrip() for ln in lines])
    if is_save_cmd(code) or calls_save_program(code, save_progs):
        out = join_path_notes(join_tempfile_notes(out))
    out = drop_optional_notfound(out)
    # drop trailing "end of do-file" console lines and surrounding blanks
    while out and out[-1] == "":
        out.pop()
    while out and out[0] == "":
        out.pop(0)
    return out


def _decimals(tok):
    t = tok.replace(",", "").lower()
    if "e" in t:
        mant, ex = t.split("e")
        d = len(mant.split(".")[1]) if "." in mant else 0
        return d - int(ex)
    return len(t.split(".")[1]) if "." in t else 0


def _is_num(t):
    return bool(NUM.match(t.lower())) and any(c.isdigit() for c in t)


def token_cmp(a, b):
    """Compare expected token a with actual token b: 'exact', 'approx' or None (differs).

    Rules 2026-11-24.2: integers (no point, no exponent) must be equal in value; decimals must
    print the same number of decimals and lie within one unit of the expected last digit
    ('approx' when not identical); exponent forms are compared by value at the mantissa's precision.
    """
    if a == b:
        return "exact"
    if not (_is_num(a) and _is_num(b)):
        return _embedded_cmp(a, b)
    al, bl = a.lower(), b.lower()
    try:
        x = float(al.replace(",", ""))
        y = float(bl.replace(",", ""))
    except ValueError:
        return None
    if "." not in al and "e" not in al:  # integer
        return "exact" if ("." not in bl and "e" not in bl and x == y) else None
    if "e" not in al and _decimals(al) != _decimals(bl):
        return None
    if x == y:
        return "exact"
    unit = 10.0 ** (-_decimals(al))
    return "approx" if abs(x - y) <= unit * 1.000001 else None


# A number inside a token: separated thousands, a decimal (".0123" too), or digits; optional exponent. No sign: a
# "-" stays text on both sides. ",\d{3}" binds only as a separator, so "1,2" is two numbers and a comma.
EMBEDDED_NUM = re.compile(r"((?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d*\.\d+|\d+)(?:[eE][-+]\d+)?)")


def _embedded_cmp(a, b):
    """Rule 2 (.26): numbers inside a token with other characters ("(2,317", "(0.1234)", "obs)") are compared by the
    same number rules; the text around them must be identical, piece for piece."""
    pa, pb = EMBEDDED_NUM.split(a), EMBEDDED_NUM.split(b)
    if len(pa) != len(pb) or len(pa) == 1:
        return None
    res = "exact"
    for k, (x, y) in enumerate(zip(pa, pb)):
        if k % 2 == 0:
            if x != y:
                return None
            continue
        c = token_cmp(x, y)
        if c is None:
            return None
        if c == "approx":
            res = "approx"
    return res


def tokens_equal(a, b):
    return token_cmp(a, b) is not None


def line_cmp(a, b, strict=False, above=(None, None)):
    """Return (ok, n_approx). strict also requires identical spacing after right-trimming. `above` = the previous
    output line of each side (a's, b's), for the wording table's context column (.34)."""
    a, b = tempfile_placeholder(a), tempfile_placeholder(b)
    if not strict:
        a, b = reword(a, above[0]), reword(b, above[1])
    if strict:
        pa, pb = re.split(r"(\s+)", a.rstrip()), re.split(r"(\s+)", b.rstrip())
        if len(pa) != len(pb) or any(pa[k] != pb[k] for k in range(1, len(pa), 2)):
            return False, 0
        ta, tb = pa[0::2], pb[0::2]
    else:
        ta, tb = a.split(), b.split()
    if len(ta) != len(tb):
        return False, 0
    n = 0
    for x, y in zip(ta, tb):
        c = token_cmp(x, y)
        if c is None:
            return False, 0
        n += c == "approx"
    return True, n


def lines_equal(a, b, above=(None, None)):
    return line_cmp(a, b, above=above)[0]


ZERO_RESIDUE = re.compile(r"[-+]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)[eE][-+]?[0-9]+")
ZERO_RESIDUE_INDEXES = (1, 4, 5)


def _zero_row(line):
    label, pipe, cells = line.partition("|")
    cells = cells.split()
    if not pipe or not label.strip() or len(cells) != 6:
        return None
    if (cells[0], cells[2], cells[3]) != ("0", "0.00", "1.000"):
        return None
    for j in ZERO_RESIDUE_INDEXES:
        token = cells[j]
        if token != "0" and (not ZERO_RESIDUE.fullmatch(token) or abs(float(token)) >= 1e-8):
            return None
        cells[j] = "0"
    return label, cells


def _set_aside_zero_pair(a, b):
    """Normalize only the three residue cells of a qualifying pair (section 7, .35)."""
    x, y = _zero_row(a), _zero_row(b)
    if x is None or y is None or len(a.split()) != len(b.split()):
        return a, b, 0
    return x[0] + "| " + " ".join(x[1]), y[0] + "| " + " ".join(y[1]), len(ZERO_RESIDUE_INDEXES)


def _set_aside_zeroes(expected, actual):
    if len(expected) != len(actual):
        return expected, actual, 0
    if not expected:
        return expected, actual, 0
    exp, act, counts = zip(*(_set_aside_zero_pair(a, b) for a, b in zip(expected, actual)))
    return exp, act, sum(counts)


def block_diff(exp, act, plain=False, *, zeroes=False):
    """Return None if outputs match, else a short description of the first difference."""
    e = list(exp.plain if plain else exp.out)
    a = list(act.plain if plain else act.out)
    if len(e) != len(a):
        # report first differing line
        for i in range(min(len(e), len(a))):
            if not lines_equal(e[i], a[i], (e[i - 1] if i else None, a[i - 1] if i else None)):
                return f"line {i + 1}: expected {e[i]!r} got {a[i]!r}"
        return f"expected {len(e)} lines, got {len(a)}"
    ce, ca, _ = _set_aside_zeroes(e, a) if zeroes else (e, a, 0)
    for i, (x, y) in enumerate(zip(ce, ca)):
        # .34 context reads the line above as printed, so it comes from the unnormalized output.
        if not lines_equal(x, y, (e[i - 1] if i else None, a[i - 1] if i else None)):
            x, y = e[i], a[i]
            return f"line {i + 1}: expected {x!r} got {y!r}"
    return None


def lines_cmp(eo, ao, strict=False):
    """Compare two lists of output lines: (ok, number of one-unit decimal differences)."""
    if len(eo) != len(ao):
        return False, 0
    n = 0
    for i, (x, y) in enumerate(zip(eo, ao)):
        ok, k = line_cmp(x, y, strict, (eo[i - 1] if i else None, ao[i - 1] if i else None))
        if not ok:
            return False, 0
        n += k
    return True, n


def out_cmp(exp, act, strict=False, plain=False):
    """Compare two blocks' output. `plain` compares it without the 8.1 save-note join (an ambiguous row)."""
    return lines_cmp(*((exp.plain, act.plain) if plain else (exp.out, act.out)), strict)


# Section 6 (.31): the last output line of a block may be a machine directory. "Directory path" is a shape: an absolute
# path, a drive letter and a separator, a UNC prefix, or a leading slash.
DIR_LINE = re.compile(r"^(?:[A-Za-z]:[\\/]|\\\\|/)\S")


def dir_line_rest(eo, ao, run_cwd):
    """(.31) The two outputs without their last non-blank line, when section 6's three conditions on that line hold:
    the expected line has the shape of an absolute directory path, the actual line is the run's working directory
    (`run_cwd`, the absolute path the harness gave the engine), and each output keeps at least one other non-blank
    line. Returns None otherwise. The caller compares what is left as section 2 says."""
    if not run_cwd:
        return None
    ei = max((i for i, x in enumerate(eo) if x.strip()), default=None)
    ai = max((i for i, x in enumerate(ao) if x.strip()), default=None)
    if ei is None or ai is None or not DIR_LINE.match(eo[ei].strip()) or ao[ai].strip() != run_cwd:
        return None
    er, ar = eo[:ei] + eo[ei + 1:], ao[:ai] + ao[ai + 1:]
    if not any(x.strip() for x in er) or not any(x.strip() for x in ar):
        return None
    return er, ar


# Session settings that are not counted (versioned with the rules).
NOT_COUNTED = re.compile(r"^(?:(?:cap|capt|captu|captur|capture|qui|quie|quiet|quietl|quietly)\s+)?"
                         r"(?:set\s+(?:more|rmsg|linesize|pagesize|scrollbufsize|trace|logtype|tracedepth)\b|"
                         r"version\b|vers\b|pause\b)")
VOLATILE_CLOCK = re.compile(r"c\(\s*(?:current_date|current_time|hostname|username|pwd|memory|processors\w*)\s*\)|"
                            r"\$S_DATE|\$S_TIME|^timer\b|^pwd\b|^query\b|^creturn\b|^memory\b|^about\b")
VOLATILE_RNG = re.compile(r"\br(?:uniform|uniformint|normal|binomial|poisson|beta|chi2|exponential|gamma|"
                          r"hypergeometric|igaussian|logistic|nbinomial|t|weibull|weibullph)\s*\(|"
                          r"(?:^|:\s*)(?:bootstrap|bs|bsample|simulate|sample|splitsample|permute|rwolf|rwolf2|wyoung)\b")


def _cmd_body(key):
    """Command text without the capture/quietly/noisily prefixes."""
    return re.sub(r"^(?:(?:cap|capt|captu|captur|capture|qui|quie|quiet|quietl|quietly|n|no|noi|nois|noisi|"
                  r"noisil|noisily)\s+)+", "", key)


def volatile(key):
    body = _cmd_body(key)
    if VOLATILE_CLOCK.search(body):
        return "clock"
    if VOLATILE_RNG.search(body):
        return "rng"
    return None


# .16: under a declared path map, the one output line of a `cd`/`chdir` block is the machine's directory.
# One optional prefix, as the held-out scorer's owner agreed. `pwd` is not here: section 6 already excludes it whole.
MAP_ENV = re.compile(r"^(?:(?:cap|capt|captu|captur|capture|qui|quie|quiet|quietl|quietly|n|no|noi|nois|noisi|"
                     r"noisil|noisily)\s+)?(?:cd|chdir)(?![\w.])")


def _one_nonblank(lines):
    return sum(1 for x in lines if x.strip()) == 1


# A directive block (`#delimit ;`, `#delimit cr`, the glued `# delimit;` form, .42) is set aside: it is never a counted row.
# What the authors' Stata prints for it is its one announcement line; anything else printed in the block is leftover
# directive output. It is compared and reported beside the score (`directive_residual`), never as a row (.42).
ANNOUNCEMENTS = ("delimiter now ;", "delimiter now cr")


class Rows(list):
    """The rows of match_logs. `directive_residual` is the report of leftover directive output; it is not a row."""
    directive_residual = ()


def _directive_residual(out):
    """The output of a directive's block without its first announcement line and without outer blank lines."""
    lines = list(out)
    for k, ln in enumerate(lines):
        if normkey(ln) in ANNOUNCEMENTS:
            del lines[k]
            break
    return clean_out(lines)


def _residual_entry(b, act, j, stop_j):
    """{line, cmd, expected, got} for a set-aside directive block whose residual output differs between the logs, else
    None. `act` is the engine's blocks, `j` the aligned one. A block aligned to the engine's stop is not looked at."""
    if j is None or act[j].kind != "directive" or j == stop_j:
        return None
    eo, ao = _directive_residual(b.out), _directive_residual(act[j].out)
    if lines_cmp(eo, ao)[0]:
        return None
    first = next(((x, y) for x, y in zip(eo + [None], ao + [None]) if x is None or y is None or not lines_equal(x, y)),
                 (None, None))
    return {"line": b.lineno, "cmd": b.key, "expected": first[0], "got": first[1]}


def align_key(key):
    """Path-like tokens reduce to their basename for alignment only (authors' paths cannot appear in our run)."""
    def base(tok):
        q = tok.strip('"\'`')
        if "\\" in q or q.startswith("/") or q.startswith("~") or re.match(r"^[A-Za-z]:", q) or \
                (tok.startswith('"') and "/" in q):
            return re.split(r"[\\/]", q.rstrip("/\\"))[-1]
        return tok
    return " ".join(base(t) for t in key.split(" "))


def align_blocks(exp, act):
    """Section 2 alignment: {expected index: actual index} for the blocks whose command texts pair, in order (longest
    common subsequence on align_key). (.43) A blank echo, an empty prompt, on either side takes no part: it is not
    counted, so it never pairs and never decides which counted blocks pair. A transcript's closing `. ` and a log's
    extra empty prompts before a block cannot take that block's place in the subsequence."""
    ie = [i for i, b in enumerate(exp) if b.kind != "blank"]
    ia = [j for j, b in enumerate(act) if b.kind != "blank"]
    sm = difflib.SequenceMatcher(a=[align_key(exp[i].key) for i in ie], b=[align_key(act[j].key) for j in ia],
                                 autojunk=False)
    pair = {}
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                pair[ie[i1 + k]] = ia[j1 + k]
    return pair


STOP_RE = re.compile(r"^\*\* ose: (unsupported|error|crash):")
EXIT_CLASS = {1: "error", 2: "unsupported", 3: "crash"}  # the CLI's exit codes (io-contract)


def match_logs(expected_text, actual_text, exit_code=None, dofile_text=None, path_mapped=False,
               timed_out=False, run_cwd=None):
    """Match per MATCH_RULES_VERSION. Returns one row per counted or excluded expected block.

    Row fields: cmd, line, has_output, cls (MATCH, AMBIGUOUS, UNSUPPORTED, NOT_RUN, WRONG, ERROR, CRASH),
    excluded (None, 'clock', 'rng'), approx (count), strict (bool), ok (witnessed credit),
    ok_unwitnessed, why, map_output (.16: True when the one output line of a `cd`/`chdir` block was set aside
    because the run declared a path map; such a row is never witnessed credit), dir_set_aside (.31: True when the last
    output line, a machine directory, was set aside; `run_cwd` is the absolute working directory the engine ran in),
    numerical_zero_cells_set_aside (.35: number of output cells skipped by the headline),
    ee_trace_set_aside (.44: True when the expected block's leading converged EE-criterion trace was set aside).
    """
    dof = None
    if dofile_text is not None:
        dof = doread.DoFile(dofile_text)
        if not dofile_applies(expected_text, dof):
            dof = None
    progs = save_programs(dofile_text) if dofile_text is not None else frozenset()
    exp = parse_log(expected_text, dof, progs)
    witness_dirs(exp)
    # Rule 7c (.23): where the engine stopped. The process status decides whether it stopped; the transcript only
    # says where. The CLI writes its stop line (`** ose: <class>: ...`) as the transcript's last line exactly when it
    # exits 1 (error), 2 (unsupported) or 3 (crash), and never on exit 0.
    #  - exit 0: the run ended cleanly. A last line shaped like a stop line is ordinary output, compared as such.
    #  - exit 1, 2, 3: the run stopped, with that class. A stop-shaped last line is the CLI's record. parse finds it by
    #    position and takes it out (_echo_blocks_r): when it ends the last block's output that block is compared
    #    without it; when it falls in output that belongs to no block (after a new log header) the stop is held and
    #    the last block takes it. Text equal to the record elsewhere in the output is ordinary output.
    #  - timed_out, or any other status (a signal, a status outside the contract): the run stopped as a CRASH. The CLI
    #    wrote no record, so no line is taken out and the last block takes the stop. A timeout has no process status;
    #    the caller says so with timed_out=True, never with a stand-in code.
    #  - status unknown (None: scoring a transcript alone): a stop-shaped last line is read as a stop, and the run is
    #    never taken as a clean end, so the session-end fallback credits nothing. Both can only withhold credit.
    stop_kind, stop_held, stop_why = None, False, None
    known_clean = exit_code == 0 and not timed_out
    record = actual_text is not None and not timed_out and (exit_code is None or exit_code in EXIT_CLASS)
    act, rec, owner = _parse(actual_text, dof, record=True, save_progs=progs) if record else \
        ((parse_log(actual_text, dof, progs) if actual_text is not None else []), None, None)
    if timed_out:
        stop_kind, stop_held, stop_why = "crash", True, "engine timed out"
    elif exit_code is not None and exit_code != 0 and exit_code not in EXIT_CLASS:
        stop_kind, stop_held, stop_why = "crash", True, f"engine exit status {exit_code}"
    elif rec is not None:
        stop_kind = EXIT_CLASS.get(exit_code, STOP_RE.match(rec).group(1))
        stop_why, stop_held = rec, owner is None
    elif exit_code in EXIT_CLASS:
        stop_kind, stop_held, stop_why = EXIT_CLASS[exit_code], True, f"engine exit code {exit_code}"
    pair = align_blocks(exp, act)
    # .44 (section 6): an expected block's leading converged EE-criterion trace is optional when the aligned actual
    # block prints no trace-shaped line. A trace the engine prints is compared as usual.
    ee_set_aside = set()
    for i, j in pair.items():
        if has_ee_line(act[j].out) or has_ee_line(act[j].plain):
            continue
        out2, plain2 = drop_ee_trace(exp[i].out), drop_ee_trace(exp[i].plain)
        if out2 is not exp[i].out or plain2 is not exp[i].plain:
            exp[i].out, exp[i].plain = out2, plain2
            ee_set_aside.add(i)
    stop_j = len(act) - 1 if stop_kind else None
    cls_of_stop = {"unsupported": "UNSUPPORTED", "error": "ERROR", "crash": "CRASH"}
    rows, stopped, residual = [], False, []
    last_aligned = max(pair.values(), default=-1)
    # .28 (section 3): an unaligned stop falls on the first counted row after the last COUNTED row that is aligned (the
    # first counted row when none is). A blank or comment echo equal to one of the engine's marks nothing, and a
    # counted row the engine skipped before rows it did run is not the failing command.
    last_counted_aligned = max((i for i, b in enumerate(exp)
                                if pair.get(i) is not None and not (b.is_comment or b.is_logcmd or b.not_counted)),
                               default=-1)
    for i, b in enumerate(exp):
        if b.is_comment or b.is_logcmd or b.not_counted:
            if b.kind == "directive" and not stopped:
                entry = _residual_entry(b, act, pair.get(i), stop_j)
                if entry is not None:
                    residual.append(entry)
            continue
        j = pair.get(i)
        # Section 3 (.13): a row earns credit only when the expected and the actual echo are both plain.
        amb = b.kind != "plain" or (j is not None and act[j].kind != "plain")
        # .15: when either echo was read from the do-file, the two commands must be equal.
        if not amb and j is not None and (b.read or act[j].read) and b.code != act[j].code:
            amb = True
        row = {"cmd": b.key, "line": b.lineno, "_sess": b.sess, "has_output": bool(b.plain if amb else b.out),
               "excluded": b.volatile, "approx": 0, "strict": False, "why": None, "echo_ambiguous": amb,
               "read": b.read, "map_output": False, "dir_set_aside": False, "numerical_zero_cells_set_aside": 0,
               "ee_trace_set_aside": i in ee_set_aside}
        if stopped:
            row.update(cls="NOT_RUN", why="after the engine stopped")
        elif j is None:
            if stop_kind and stop_j is not None and stop_j > last_aligned and i > last_counted_aligned:
                # the engine stopped on a block we could not align; the first unaligned block takes the stop
                row.update(cls=cls_of_stop[stop_kind], why="engine stopped here (unaligned)")
                stopped = True
            else:
                row.update(cls="NOT_RUN", why="not run")
        else:
            eo, ao = (b.plain, act[j].plain) if amb else (b.out, act[j].out)
            if (path_mapped and j != stop_j and b.code and MAP_ENV.match(b.code) and _one_nonblank(eo)
                    and _one_nonblank(ao)):
                # .16: the directory line describes the machine; the echo is still aligned and compared.
                row.update(has_output=False, map_output=True,
                           cls="AMBIGUOUS" if amb else "MATCH",
                           why="the echo does not settle what the command is" if amb else None)
                rows.append(row)
                continue
            if not amb and (is_save_cmd(b.save_code) or calls_save_program(b.save_code, progs)):
                # 8.9: a save note on the authors' own path; NAME compared by the engine's components below run_cwd.
                eo, ao = save_note_names(eo, ao, run_cwd)
            # .38: a `graph export` block is compared literally first, then with its write notes rewritten by R-rel.
            pairs = [(eo, ao)]
            ve, va = export_view(b, b.wdir), export_view(act[j], run_cwd)
            if ve is not None or va is not None:
                pairs.append((ve.out if ve is not None else eo, va.out if va is not None else ao))
            zeroes = not amb and j != stop_j
            for eo, ao in pairs + [pairs[0]]:
                if zeroes:
                    eo_cmp, ao_cmp, count = _set_aside_zeroes(eo, ao)
                    row["numerical_zero_cells_set_aside"] = count
                else:
                    eo_cmp, ao_cmp = eo, ao
                ok, napx = lines_cmp(eo_cmp, ao_cmp)
                if ok:
                    break
            if not ok and j != stop_j:
                # .31: the last line is a machine directory (section 6); every other line must compare as section 2 says.
                rest = dir_line_rest(eo_cmp, ao_cmp, run_cwd)
                if rest is not None:
                    ok, napx = lines_cmp(*rest)
                    row["dir_set_aside"] = ok
            if j == stop_j and stop_held:
                row.update(cls=cls_of_stop[stop_kind], why=stop_why)
                stopped = True
            elif j == stop_j and (not ok or stop_kind != "error"):
                # Only an ERROR can be the authors' own stop: their log can show the same Stata error at the same
                # command. A log made by Stata never shows the engine's UNSUPPORTED or CRASH, so output equal to the
                # authors' is never a match there (.23). The engine prints its own message on both, so this
                # changes no transcript it writes today; it makes the point a rule instead of a consequence.
                row.update(cls=cls_of_stop[stop_kind], why=(act[j].out[-2] if len(act[j].out) > 1 else stop_why))
                stopped = True
            elif ok and amb:
                row.update(cls="AMBIGUOUS", why="the echo does not settle what the command is")
                if j == stop_j:
                    stopped = True
            elif ok:
                row.update(cls="MATCH", approx=napx,
                           strict=any(lines_cmp(x, y, strict=True)[0] for x, y in pairs))
                if j == stop_j:
                    stopped = True  # the authors' log shows the same stop
            else:
                row.update(cls="WRONG", why=block_diff(b, act[j], plain=amb, zeroes=zeroes))
        rows.append(row)
    # Witness rule (section 2, .18): a silent block is credited only if the next counted output-bearing block in
    # the same recorded session of the expected log matches. With none, the session-end fallback: credited if the
    # engine ended without a stop and that session has a matching output-bearing block. A header or footer block
    # (rule 7a) ends a session, so output from another session never witnesses a silent command.
    counted = [r for r in rows if not r["excluded"]]
    out_match_in = {r["_sess"] for r in counted if r["has_output"] and r["cls"] == "MATCH"}
    clean_end = stop_kind is None and known_clean
    for k, r in enumerate(counted):
        r["ok_unwitnessed"] = r["cls"] == "MATCH"
        if r["cls"] != "MATCH" or r["has_output"]:
            r["ok"] = r["cls"] == "MATCH"
            continue
        nxt = next((q for q in counted[k + 1:] if q["has_output"] or q["_sess"] != r["_sess"]), None)
        if nxt is not None and nxt["_sess"] == r["_sess"]:
            r["ok"] = nxt["cls"] == "MATCH"
        else:
            r["ok"] = clean_end and r["_sess"] in out_match_in
    for r in rows:
        del r["_sess"]
        if r["map_output"]:
            r["ok"] = False  # .16: nothing witnessed on either side, so never headline credit
        if r["excluded"]:
            r["ok"] = r["ok_unwitnessed"] = None
    rows = Rows(rows)
    rows.directive_residual = residual
    return rows


CLASSES = ("MATCH", "AMBIGUOUS", "UNSUPPORTED", "NOT_RUN", "WRONG", "ERROR", "CRASH")


def summarize(rows):
    c = [r for r in rows if not r["excluded"]]
    wo = [r for r in c if r["has_output"]]
    out = {
        "commands": len(c),
        "matched": sum(bool(r["ok"]) for r in c),
        "matched_unwitnessed": sum(bool(r["ok_unwitnessed"]) for r in c),
        "matched_strict": sum(bool(r["ok"]) and (r["strict"] or not r["has_output"]) for r in c),
        "with_output": len(wo),
        "with_output_matched": sum(bool(r["ok"]) for r in wo),
        "approx_tokens": sum(r["approx"] for r in c),
        "excluded_clock": sum(r["excluded"] == "clock" for r in rows),
        "excluded_rng": sum(r["excluded"] == "rng" for r in rows),
        "map_output_set_aside": sum(bool(r.get("map_output")) for r in c),
        "dir_line_set_aside": sum(bool(r.get("dir_set_aside")) for r in c),
        "numerical_zero_cells_set_aside": sum(r.get("numerical_zero_cells_set_aside", 0) for r in c),
        "ee_trace_set_aside": sum(bool(r.get("ee_trace_set_aside")) for r in c),
    }
    for k in CLASSES:
        out["cls_" + k] = sum(r["cls"] == k for r in c)
    return out
