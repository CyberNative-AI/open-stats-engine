"""Rules section 1, "Read from the do-file" (.15): the harness's own reading of a case's do-file.

This module is the scorer's, not the engine's: it imports nothing from the engine, and the held-out scorer writes
its own from the rules text. It answers one question for an echo the log alone does not settle: which statement of
the do-file printed it, in which delimiter mode, and what is that statement with its comments removed.

Two readings of the do-file are made, one that treats "..." and `"..."' as strings (a // or /* inside them is
text) and one that does not. A place is read only when both readings give the same answer (section 1, .15 (b)).
"""
import re

DIRECTIVE = re.compile(r"^#\s*d(?:e(?:l(?:i(?:m(?:i(?:t)?)?)?)?)?)?\s+(;|cr)\s*;?$")
# The authors' log for deposit 25198 (l.11-13) shows `. # delimit;clear;` then `delimiter now ;`: a `;` glued to the
# word is a directive that starts `;` mode. Only that witnessed form is set aside (full word `delimit`, no space
# before the `;`, trailing text only a bare `clear;`). Other trailing text (`# delimit;count;`) is not read here.
GLUED = re.compile(r"^#\s*delimit;(?:\s*clear\s*;)?$")
PREFIX = r"(?:(?:cap|capt|captu|captur|capture|qui|quie|quiet|quietl|quietly|n|no|noi|nois|noisi|noisil|noisily)\s+)*"
NESTED = re.compile(r"^" + PREFIX + r"(?:do|ru|run|include)(?:\s|$)")
PROGRAM = re.compile(r"^" + PREFIX + r"pr(?:o(?:g(?:r(?:a(?:m)?)?)?)?)?(?=\s|,|$)(?:\s+(\S+))?")
PROGRAM_NOT_DEFINE = {"drop", "di", "dir", "l", "li", "lis", "list", "d", "de", "des", "desc", "descr", "describ",
                      "describe"}
BLOCK_LANG = re.compile(r"^(?:mata|python)\s*:?$")
END = re.compile(r"^end$")


def _star_opens_comment(line):
    """Rules .25: in a `*` comment line, do the `/*` and `*/` pairs (nested, from the first `/*`) leave a comment
    open at the line end? Whether such a `/*` opens a comment is not witnessed, so an open one makes the mode
    unknown from the next line; a pair closed on the line leaves the same state under either reading."""
    p, d = line.find("/*"), 0
    if p < 0:
        return False
    while p < len(line):
        two = line[p:p + 2]
        if two == "/*":
            d, p = d + 1, p + 2
        elif two == "*/" and d > 0:
            d, p = d - 1, p + 2
        else:
            p += 1
    return d > 0


def _nows(s):
    return re.sub(r"\s+", "", s)


class Reading:
    """One pass over the do-file. Per line: whether it is in a known mode at top level, whether a statement or
    comment starts at its start and ends at its end, and which statements touch it."""

    def __init__(self, lines, quotes):
        n = len(lines)
        self.known = [True] * n
        self.top = [True] * n
        self.clean_start = [False] * n
        self.clean_end = [False] * n
        self.mode = ["cr"] * n
        self.touch = [[] for _ in range(n)]   # statement indexes touching the line
        self.stmts = []                        # (first, last, mode, kind, command); kind "stmt" or "directive"
        mode, depth, cont, star, semistar = "cr", 0, False, False, False
        buf, first = None, None
        braces, in_block, seen_semi, lost = 0, False, False, False
        quote, cq = None, 0                    # open simple string; compound-quote nesting

        def finish(last, kind="stmt", text=None):
            nonlocal buf, first, mode, braces, in_block, seen_semi, lost
            cmd = re.sub(r"\s+", " ", text if text is not None else "".join(buf)).strip()
            i = len(self.stmts)
            top = braces == 0 and not in_block
            self.stmts.append((first, last, mode, kind, cmd, top))
            for k in range(first, last + 1):
                self.touch[k].append(i)
            buf, first = None, None
            if kind == "directive":
                return
            if cmd.startswith("#d"):
                lost = True                    # a directive in a form this reading does not settle
            if seen_semi and NESTED.match(cmd):
                lost = True                    # C1: the mode after a nested file is not known
            if in_block:
                if END.match(cmd):
                    in_block = False
                return
            m = PROGRAM.match(cmd)
            if (m and (m.group(1) or "") not in PROGRAM_NOT_DEFINE) or BLOCK_LANG.match(cmd):
                in_block = True
                return
            if cmd.startswith("}"):
                braces -= 1
            if cmd.endswith("{"):
                braces += 1
            if braces < 0:
                lost = True

        for li, raw in enumerate(lines):
            line = raw
            self.mode[li] = mode
            self.top[li] = braces == 0 and not in_block
            self.clean_start[li] = (depth == 0 and not cont and not star and not semistar and buf is None
                                    and quote is None and cq == 0)
            if lost:
                self.known[li] = False
            stripped = line.strip()
            # A directive on a line of its own, at a statement start, in either mode.
            if self.clean_start[li] and (DIRECTIVE.match(stripped) or GLUED.match(stripped)):
                first = li
                newmode = "semi" if GLUED.match(stripped) or DIRECTIVE.match(stripped).group(1) == ";" else "cr"
                finish(li, "directive", stripped)
                mode = newmode
                seen_semi = seen_semi or mode == "semi"
                self.clean_end[li] = True
                continue
            cont_next, p, L = False, 0, len(line)
            if semistar:
                q = line.find(";")
                if q < 0:
                    p = L
                else:
                    semistar, p = False, q + 1
            elif star:
                # a "*" comment continued with ///
                star = False
                if re.search(r"(^|\s)///", line):
                    star = True
                if _star_opens_comment(line):
                    lost = True                # .25: an open `/*` inside a `*` comment line
                p = L
            elif depth == 0 and buf is None and quote is None and cq == 0 and not cont and mode == "cr" \
                    and stripped.startswith("*"):
                if re.search(r"(^|\s)///", line):
                    star = True
                if _star_opens_comment(line):
                    lost = True                # .25: an open `/*` inside a `*` comment line
                p = L
            while p < L:
                c, two = line[p], line[p:p + 2]
                if depth > 0:
                    if two == "/*":
                        depth, p = depth + 1, p + 2
                    elif two == "*/":
                        depth, p = depth - 1, p + 2
                    else:
                        p += 1
                    continue
                if quotes and quote is not None:
                    if c == '"':
                        quote = None
                    buf.append(c)
                    p += 1
                    continue
                if quotes and cq > 0:
                    if two == '`"':
                        cq, p = cq + 1, p + 2
                        buf.append(two)
                    elif two == '"\'':
                        cq, p = cq - 1, p + 2
                        buf.append(two)
                    else:
                        buf.append(c)
                        p += 1
                    continue
                if two == "/*":
                    depth, p = 1, p + 2
                    if buf is not None:
                        buf.append(" ")
                    continue
                if two == "//" and (p == 0 or line[p - 1] in " \t"):
                    if line[p:p + 3] == "///":
                        cont_next = True
                    break
                if mode == "semi" and c == ";":
                    if buf is None:
                        first, buf = li, []
                    finish(li)
                    p += 1
                    continue
                if buf is None:
                    if c in " \t":
                        p += 1
                        continue
                    first, buf = li, []
                    if mode == "semi" and c == "*":
                        # a "*" comment statement in ; mode runs to the next ";"; its text is not a command
                        q = line.find(";", p)
                        buf, first = None, None
                        if q < 0:
                            semistar = True
                            break
                        p = q + 1
                        continue
                if quotes and c == '"':
                    quote = '"'
                elif quotes and two == '`"':
                    cq = 1
                    buf.append(two)
                    p += 2
                    continue
                buf.append(c)
                p += 1
            if quote is not None:
                lost = True                    # a string does not span lines
                self.known[li] = False
                quote = None
            # end of line
            if mode == "cr":
                if buf is not None and not cont_next and depth == 0 and cq == 0:
                    finish(li)
                elif buf is not None:
                    buf.append(" ")
            elif buf is not None:
                buf.append(" ")
            cont = cont_next
            self.clean_end[li] = depth == 0 and not cont and not star and not semistar and buf is None and cq == 0
        if buf is not None or depth or cont or star or semistar or cq:
            # an unterminated statement at the end: not known whether it ran
            for k in range(first if first is not None else len(lines) - 1, len(lines)):
                self.known[k] = False

    def place(self, i, j):
        """The reading of lines [i, j) as one unit: ("stmt", mode, command), ("comment", mode, ""),
        ("directive", mode, text), or None when the lines are not one complete unit at top level in a known mode."""
        if not all(self.known[i:j]) or not all(self.top[i:j]) or not self.clean_start[i] or not self.clean_end[j - 1]:
            return None
        ids = sorted({s for k in range(i, j) for s in self.touch[k]})
        if not ids:
            return ("comment", self.mode[i], "")
        if len(ids) != 1:
            return None
        first, last, mode, kind, cmd, top = self.stmts[ids[0]]
        if first < i or last > j - 1 or not top:
            return None
        if kind == "directive":
            return ("directive", mode, cmd)
        return ("stmt", mode, cmd) if cmd else ("comment", mode, "")


class DoFile:
    """A case's do-file, read twice (with and without string quoting)."""

    def __init__(self, text):
        self.lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
        if self.lines and self.lines[-1] == "":
            self.lines.pop()
        self.nows = [_nows(x) for x in self.lines]
        self.readings = (Reading(self.lines, True), Reading(self.lines, False))

    def places(self, pieces):
        """Every place of an echo: (i, j) such that do-file lines i..j-1, compared with all blanks removed, are
        given in order by the echo's lines, each do-file line by one or more consecutive echo lines, a line being
        complete at the first echo line after which the texts are equal."""
        pc = [_nows(p) for p in pieces]
        if not pc or not pc[0]:
            return []
        out = []
        for i, t in enumerate(self.nows):
            if not t.startswith(pc[0]):
                continue
            j = self._tile(pc, i)
            if j is not None:
                out.append((i, j))
        return out

    def _tile(self, pc, i):
        k, j, n = 0, i, len(pc)
        while k < n:
            if j >= len(self.nows):
                return None
            t, acc = self.nows[j], ""
            while True:
                if k >= n:
                    return None
                acc += pc[k]
                k += 1
                if acc == t:
                    break
                if not t.startswith(acc):
                    return None
            j += 1
        return j

    def read(self, pieces):
        """Section 1 (.15): (kind, mode, command) for an echo, or None when it stays unread. Every place must give
        the same lines and both readings the same unit at every place."""
        pl = self.places(pieces)
        if not pl:
            return None
        texts = {tuple(x.rstrip() if k else x.strip() for k, x in enumerate(self.lines[i:j])) for i, j in pl}
        if len(texts) != 1:
            return None
        got = set()
        for i, j in pl:
            for r in self.readings:
                got.add(r.place(i, j))
        if len(got) != 1 or None in got:
            return None
        return got.pop()

    def in_order(self, echoes):
        """C4: every echo (list of pieces) has a place, each after the one before."""
        pos = 0
        for pieces in echoes:
            starts = [i for i, j in self.places(pieces) if i >= pos]
            if not starts:
                return False
            i = min(starts)
            pos = self._tile([_nows(p) for p in pieces], i)
        return True
