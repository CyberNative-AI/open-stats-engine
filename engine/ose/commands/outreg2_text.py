"""outreg2 without `word`: an engine-owned tab-delimited table, and with `excel` an XML copy.

The console lines are what open logs witness: the default form prints `dir : seeout`;
with `excel` it first prints the file name as typed plus `.xml`. No open package ships an
outreg2 text or XML file, so the file layout is ours (docs/estimators/outreg2.md) and is
not a copy of outreg2's file. Its numbers come from e(b) and e(V) of the stored fit.
"""
import math
import os
import re
import stat
from pathlib import Path

from .. import fvars
from ..errors import StataError, Unsupported
from ..missing import MAXDOUBLE
from ..syntax import parse_options, split_top
from .core import path_of, write_output
from .esttab import _star

SUPPORTED = {"ctitle", "dec", "nocons", "replace", "append", "excel", "sortvar", "asterisk"}
VALUED = {"ctitle", "dec", "sortvar", "asterisk"}
LATER = {"label", "drop", "nonotes"}
STARS = ((0.01, "***"), (0.05, "**"), (0.1, "*"))
LEGEND = "*** p<0.01, ** p<0.05, * p<0.1"
NOTES = {"robust": "Robust standard errors in parentheses", "conventional": "Standard errors in parentheses"}
FOOTERS = ("Observations", "R-squared")
HEADING = "VARIABLES"
TITLE_KEY = "@title"
TERM = re.compile(r"[A-Za-z0-9_.#-]+")
DECIMAL = r"-?[0-9]+\.[0-9]{1,9}"
COEFFICIENT = re.compile(DECIMAL + r"\*{0,3}")
STDERR = re.compile(r"\(" + DECIMAL + r"\)\*{0,3}")
COUNT = re.compile(r"[1-9][0-9]{0,2}(?:,[0-9]{3})*")
# A column title is printable ASCII without a tab, so one line holds every title.
TITLE = re.compile(r"[ -~]{0,244}")
COMPONENT = re.compile(r"[A-Za-z0-9_ -]+(?:\.[A-Za-z0-9_-]+)?")
TARGET = re.compile(r'using\s+("[^"\r\n]*"|[^"\s,]+)')
MAX_DOCUMENT = 2 * 1024 * 1024
MAX_CELLS = 32_768
REFUSAL = "outreg2 append requires an intact text table written by this engine"


def _target(head):
    """Return (name as typed, file name to write, quoted). Paths stay inside the working directory."""
    match = TARGET.fullmatch(head.strip())
    if match is None:
        if re.search(r"\busing\b", head) and not head.strip().startswith("using"):
            raise Unsupported("outreg2 with a list of stored estimates is not supported")
        raise Unsupported("outreg2 using requires one file name")
    typed = match[1]
    quoted = typed.startswith('"')
    name = typed[1:-1] if quoted else typed
    if name.startswith("\\") or re.match(r"[A-Za-z]:", name):
        return typed, name, quoted  # path_of keeps its foreign-path r(603)
    parts = re.split(r"[\\/]", name)
    if (name.startswith(("/", "~")) or not all(COMPONENT.fullmatch(part) for part in parts)
            or any(part.strip(" ") != part for part in parts)):
        raise Unsupported("outreg2 using requires a relative file name inside the working directory")
    last = parts[-1]
    if "." in last:
        if last.rsplit(".", 1)[1].lower() != "txt":
            raise Unsupported("outreg2 text form writes only a .txt file; word, tex and other forms are separate")
        return typed, name, quoted
    return typed, name + ".txt", quoted


def _options(tail):
    opts = parse_options(tail or "")
    names = set(opts)
    unknown = names - SUPPORTED
    if unknown & LATER:
        raise Unsupported(f"outreg2 option {sorted(unknown & LATER)[0]} is not supported yet")
    if unknown:
        raise Unsupported(f"outreg2 option {sorted(unknown)[0]} is not supported")
    if any((opts[key] is True) == (key in VALUED) for key in opts):
        raise Unsupported("outreg2 option in an unsupported form")
    modes = names & {"replace", "append"}
    if len(modes) != 1:
        raise Unsupported("outreg2 needs exactly one of replace or append")
    if "dec" not in opts:
        raise Unsupported("outreg2 without dec() is not supported (automatic digits)")
    digits = opts["dec"].strip()
    if re.fullmatch("[1-9]", digits) is None:
        raise Unsupported("outreg2 dec() must be from 1 to 9")
    title = None
    if "ctitle" in opts:
        raw = opts["ctitle"].strip()
        title = raw[1:-1] if len(raw) >= 2 and raw[0] == raw[-1] == '"' else raw
        # A tab cannot sit inside a tab-delimited cell; it is written as one space.
        title = title.replace("\t", " ")
        if '"' in title or "`" in title or not TITLE.fullmatch(title):
            raise Unsupported("outreg2 ctitle() must be one printable ASCII title")
    if "asterisk" in opts and opts["asterisk"].strip() != "se":
        raise Unsupported("outreg2 asterisk() supports only se")
    return ("append" in modes, "excel" in names, "nocons" in names, int(digits), title,
            opts.get("sortvar"), "asterisk" in opts)


def _fixed(value, digits):
    # Correctly rounded fixed point of the stored double; the sign shows only for a negative value.
    text = f"{value:.{digits}f}"
    return text[1:] if text.startswith("-") and not value < 0 else text


def _fit_column(it, digits, nocons, title, stars_on_se=False):
    e = it.e
    if e.get("cmd") != "regress" or not {"_b", "V", "_colnames", "_cols", "df_r", "N", "r2", "depvar"} <= e.keys():
        raise Unsupported("outreg2 text form requires a stored regress fit with e(b) and e(V)")
    names, b, covariance, cols = e["_colnames"], e["_b"], e["V"], e["_cols"]
    if (names not in ([c.name for c in cols], [c.name for c in cols] + ["_cons"])
            or len(set(names)) != len(names)
            or b.shape != (len(names),) or covariance.shape != (len(names), len(names))):
        raise Unsupported("outreg2 coefficient identities are unavailable")
    unpinned = e.get("_unpinned", {})
    if any(key in unpinned for key in ("N", "r2", "df_r")):
        raise Unsupported("outreg2 model statistics are unavailable")
    df, observations, r2 = (float(e[key]) for key in ("df_r", "N", "r2"))
    if not (0 < df <= MAXDOUBLE and 0 < observations <= MAXDOUBLE
            and observations.is_integer() and 0 <= r2 <= 1):
        raise Unsupported("outreg2 model statistics are unavailable")
    vcetype = e.get("vcetype")
    if vcetype not in (None, "Robust"):
        raise Unsupported(f"outreg2 standard-error note for vcetype {vcetype} is not supported")

    column = {}
    for j, name in enumerate(names):
        if j < len(cols) and cols[j].omitted:
            continue
        if name == "_cons" and nocons:
            continue
        estimate, variance = float(b[j]), float(covariance[j, j])
        if (name in unpinned or not TERM.fullmatch(name) or name in FOOTERS + (HEADING,)
                or not (abs(estimate) <= MAXDOUBLE and 0 < variance <= MAXDOUBLE)):
            raise Unsupported(f"outreg2 estimate or standard error for {name} is unavailable")
        se = math.sqrt(variance)
        mark = _star(estimate, se, df, STARS)
        column[name] = ([_fixed(estimate, digits), f"({_fixed(se, digits)}){mark}"] if stars_on_se
                        else [_fixed(estimate, digits) + mark, f"({_fixed(se, digits)})"])
    if not column:
        raise Unsupported("outreg2 has no coefficient to write")
    depvar = e["depvar"]
    column[TITLE_KEY] = depvar if title is None else title
    if not TITLE.fullmatch(column[TITLE_KEY]):
        raise Unsupported("outreg2 column title must be printable ASCII")
    column[FOOTERS[0]] = f"{int(observations):,}"
    column[FOOTERS[1]] = _fixed(r2, digits)
    return column, "robust" if vcetype == "Robust" else "conventional"


def _order(previous, column, sortvar):
    """Row order: earlier rows as they stand, new terms before the constant, then sortvar() names first."""
    terms = [*previous, *(term for term in column if term not in FOOTERS + (TITLE_KEY,) and term not in previous)]
    if "_cons" in terms:
        terms = [term for term in terms if term != "_cons"] + ["_cons"]
    if sortvar:
        first = [term for term in sortvar if term in terms and term != "_cons"]
        terms = first + [term for term in terms if term not in first]
    return terms


def _sortvar(it, text):
    # Canonical coefficient names in the order typed (l.x and L1.x are both L.x), duplicates dropped.
    if text is None:
        return None
    try:
        names = fvars.variables(fvars.parse(it.ds, text))
    except (StataError, Unsupported):
        raise Unsupported("outreg2 sortvar() must name variables in the data") from None
    if not names:
        raise Unsupported("outreg2 sortvar() must name variables in the data")
    return names


def _lines(columns, kind, terms):
    if (len(columns) + 1) * (2 * len(terms) + 4) > MAX_CELLS:
        raise Unsupported("outreg2 table is too large")
    lines = [["", *(f"({i})" for i in range(1, len(columns) + 1))],
             [HEADING, *(column[TITLE_KEY] for column in columns)]]
    for term in terms:
        estimates, errors = zip(*(column.get(term, ("", "")) for column in columns))
        lines.extend([[term, *estimates], ["", *errors]])
    lines.extend([footer, *(column[footer] for column in columns)] for footer in FOOTERS)
    lines.extend([[NOTES[kind]], [LEGEND]])
    return lines


def _text(lines):
    document = "".join("\t".join(line) + "\n" for line in lines).encode("ascii")
    if len(document) > MAX_DOCUMENT:
        raise Unsupported("outreg2 table is too large")
    return document


def _xml(lines):
    def escape(cell):
        return cell.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")
    rows = "".join(
        "<Row>" + "".join(f'<Cell><Data ss:Type="String">{escape(cell)}</Data></Cell>' for cell in line) + "</Row>\n"
        for line in lines)
    return ('<?xml version="1.0" encoding="US-ASCII"?>\n'
            '<Workbook xmlns="urn:schemas-microsoft-com:office:spreadsheet" '
            'xmlns:ss="urn:schemas-microsoft-com:office:spreadsheet">\n'
            '<Worksheet ss:Name="Sheet1">\n<Table>\n' + rows + "</Table>\n</Worksheet>\n</Workbook>\n").encode("ascii")


def _parse(document):
    """Strictly read back a table this writer produced; anything else refuses."""
    try:
        text = document.decode("ascii")
    except UnicodeDecodeError:
        raise Unsupported(REFUSAL) from None
    if not text.endswith("\n"):
        raise Unsupported(REFUSAL)
    lines = [line.split("\t") for line in text[:-1].split("\n")]
    if len(lines) < 8:
        raise Unsupported(REFUSAL)
    k = len(lines[0]) - 1
    if k < 1 or lines[0] != ["", *(f"({i})" for i in range(1, k + 1))]:
        raise Unsupported(REFUSAL)
    if any(len(line) != k + 1 for line in lines[1:-2]) or lines[1][0] != HEADING:
        raise Unsupported(REFUSAL)
    kinds = [key for key, note in NOTES.items() if lines[-2] == [note]]
    if len(kinds) != 1 or lines[-1] != [LEGEND]:
        raise Unsupported(REFUSAL)
    columns = [{TITLE_KEY: title} for title in lines[1][1:]]
    order = []
    if not all(TITLE.fullmatch(title) for title in lines[1][1:]):
        raise Unsupported(REFUSAL)
    body, footers = lines[2:-4], lines[-4:-2]
    if len(body) % 2 or [line[0] for line in footers] != list(FOOTERS):
        raise Unsupported(REFUSAL)
    for row, errors in zip(body[::2], body[1::2]):
        term = row[0]
        if not TERM.fullmatch(term) or term in FOOTERS + (HEADING,) or errors[0] != "" or term in order:
            raise Unsupported(REFUSAL)
        order.append(term)
        for column, estimate, error in zip(columns, row[1:], errors[1:]):
            if estimate == error == "":
                continue
            if (not (COEFFICIENT.fullmatch(estimate) and STDERR.fullmatch(error))
                    or (estimate.endswith("*") and error.endswith("*"))):
                raise Unsupported(REFUSAL)
            column[term] = [estimate, error]
    if not all(any(term in column for column in columns) for term in order):
        raise Unsupported(REFUSAL)
    for column, count, r2 in zip(columns, footers[0][1:], footers[1][1:]):
        if not (COUNT.fullmatch(count) and re.fullmatch(DECIMAL, r2)) or len(column) < 2:
            raise Unsupported(REFUSAL)
        column[FOOTERS[0]], column[FOOTERS[1]] = count, r2
    if _text(_lines(columns, kinds[0], order)) != document:
        raise Unsupported(REFUSAL)
    return columns, kinds[0], order


def _read_prior(path):
    # lstat in the caller rejects static symlinks; the open also refuses swapped ones and FIFOs.
    with open(path, "rb", opener=lambda name, flags: os.open(
        name, flags | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    )) as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise Unsupported(REFUSAL)
        document = stream.read(MAX_DOCUMENT + 1)
    if len(document) > MAX_DOCUMENT:
        raise Unsupported("outreg2 table is too large")
    return _parse(document)


def _regular_or_absent(path):
    try:
        mode = path.lstat().st_mode
    except FileNotFoundError:
        return False
    if not stat.S_ISREG(mode):
        raise Unsupported("outreg2 requires a regular local file")
    return True


def run(it, rest):
    head, tail = split_top(rest)
    typed, name, quoted = _target(head)
    append, excel, nocons, digits, title, sortvar, stars_on_se = _options(tail)
    path = Path(path_of(it, name, authored=False))
    if excel and (quoted or name == typed):
        # The console echo of a quoted or extended name is not settled by an open log.
        raise Unsupported("outreg2 excel needs an unquoted file name without an extension")
    column, kind = _fit_column(it, digits, nocons, title, stars_on_se)
    sortvar = _sortvar(it, sortvar)
    xml = path.with_suffix(".xml")
    if not path.parent.is_dir():
        raise Unsupported(f"outreg2 directory for {typed} does not exist")
    try:
        exists = _regular_or_absent(path)
        if excel:
            _regular_or_absent(xml)
        if append and not exists:
            raise Unsupported("outreg2 append requires an existing table")
        columns, prior, previous = _read_prior(path) if append else ([], kind, [])
        if prior != kind:
            raise Unsupported("outreg2 append would mix robust and conventional standard errors under one note")
        lines = _lines([*columns, column], kind, _order(previous, column, sortvar))
        document = _text(lines)
        workbook = _xml(lines) if excel else None
        write_output(path, document, replace=True)
        if workbook is not None:
            write_output(xml, workbook, replace=True)
    except OSError:
        raise StataError(f"outreg2 could not write {typed}", 603) from None
    if excel:
        it.print(typed + ".xml")
    it.print("dir : seeout")
