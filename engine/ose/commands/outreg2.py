"""Write model columns from a stored regression to an engine-owned Word table."""
import base64
import json
import math
import os
import re
import stat
from pathlib import Path

from ..errors import StataError, Unsupported
from ..interp import command
from ..missing import MAXDOUBLE
from ..rtf import render_table
from ..syntax import opt_lookup, parse_options, split_top, unquote
from .core import path_of, write_output
from .esttab import _star
from . import outreg2_text
from .outreg import TARGET

OPTIONS = "word bd() sd() rd() alpha() symbol() lab replace append"
FOOTERS = ("Observations", "R-squared")
TITLE_KEY = "@title"
STATE = re.compile(rb"\{\\\*\\oseoutregtable ([A-Za-z0-9+/=]+)\}\n")
TERM = re.compile(r"[A-Za-z0-9_.#-]+")
DECIMAL = r"-?[0-9]+\.[0-9]{1,9}"
ALPHA = re.compile(r"[0-9]*\.?[0-9]+")
SE_NOTE = "Robust standard errors in parentheses"
LEGEND = re.compile(r"\*\* p<[0-9]*\.?[0-9]+, \* p<[0-9]*\.?[0-9]+, \+ p<[0-9]*\.?[0-9]+")
COEFFICIENT = re.compile(DECIMAL + r"(?:\*{1,2}|\+)?")
STDERR = re.compile(r"\(" + DECIMAL + r"\)")
# A column title is the dependent variable's label, or its name when the label is empty.
TITLE = re.compile(r"[ -~]{1,244}")
MAX_DOCUMENT = 2 * 1024 * 1024
MAX_CELLS = 32_768


def _arguments(rest):
    head, tail = split_top(rest)
    target = TARGET.fullmatch(head.strip())
    name = unquote(target[1]) if target is not None else ""
    if not re.fullmatch(r"[A-Za-z0-9_-]+(?: [A-Za-z0-9_-]+)*(?:\.rtf)?", name, re.IGNORECASE):
        raise Unsupported("outreg2 using requires a local filename or .rtf filename")
    if not name.lower().endswith(".rtf"):
        name += ".rtf"

    opts = opt_lookup(parse_options(tail or ""), OPTIONS)
    modes = opts.keys() & {"replace", "append"}
    forms = {"word", "lab", *modes}
    if len(modes) != 1 or opts.keys() != forms | {"bd", "sd", "rd", "alpha", "symbol"}:
        raise Unsupported("outreg2 requires word, lab, bd(), sd(), rd(), alpha(), symbol() and replace or append")
    if any((opts[key] is True) != (key in forms) for key in opts):
        raise Unsupported("outreg2 option in an unsupported form")
    digits = [opts[key].strip() for key in ("bd", "sd", "rd")]
    if any(re.fullmatch("[1-9]", value) is None for value in digits):
        raise Unsupported("outreg2 precision must be from 1 to 9")
    tokens = [value.strip() for value in opts["alpha"].split(",")]
    if not all(ALPHA.fullmatch(value) for value in tokens):
        raise Unsupported("outreg2 alpha() levels must be plain decimal numbers")
    cuts = [float(value) for value in tokens]
    marks = [value.strip() for value in opts["symbol"].split(",")]
    if len(cuts) != 3 or not 0 < cuts[0] < cuts[1] < cuts[2] <= 1 or marks != ["**", "*", "+"]:
        raise Unsupported("outreg2 needs three increasing alpha levels and symbol(**, *, +)")
    # The legend is written once, by the first call, with Stata's leading-zero repair.
    legend = ", ".join(f"{mark} p<{'0' + text if text.startswith('.') else text}"
                       for mark, text in zip(marks, tokens))
    return name, "append" in modes, tuple(map(int, digits)), tuple(zip(cuts, marks)), legend


def _column_title(it, e):
    # outreg2 with lab: the variable label of the dependent variable, else its name (ado l.2075-2084).
    depvar = e.get("depvar")
    if not isinstance(depvar, str) or not TERM.fullmatch(depvar) or not it.ds.has(depvar):
        raise Unsupported("outreg2 needs the dependent variable of the stored regression")
    title = it.ds.var(depvar).label or depvar
    if not TITLE.fullmatch(title):
        raise Unsupported("outreg2 column title must be printable ASCII")
    return title


def _fit_column(it, digits, stars):
    e = it.e
    if (e.get("cmd") != "regress" or e.get("vce") != "cluster" or "wtype" in e
            or not {"_b", "V", "_colnames", "_cols", "df_r", "N", "r2"} <= e.keys()):
        raise Unsupported("outreg2 requires a stored unweighted clustered regression")
    names, b, covariance = e["_colnames"], e["_b"], e["V"]
    cols = e["_cols"]
    if (names != [c.name for c in cols] + ["_cons"] or len(set(names)) != len(names)
            or b.shape != (len(names),) or covariance.shape != (len(names), len(names))):
        raise Unsupported("outreg2 coefficient identities are unavailable")
    bd, sd, rd = digits
    df, observations, r2 = (float(e[key]) for key in ("df_r", "N", "r2"))
    if not (0 < df <= MAXDOUBLE and 0 < observations <= MAXDOUBLE
            and observations.is_integer() and abs(r2) <= MAXDOUBLE):
        raise Unsupported("outreg2 model statistics are unavailable")

    result = {}
    for j, name in enumerate(names):
        if j < len(cols) and cols[j].omitted:
            continue
        estimate, variance = float(b[j]), float(covariance[j, j])
        if (name in e.get("_unpinned", {}) or not TERM.fullmatch(name) or name in FOOTERS
                or not (abs(estimate) <= MAXDOUBLE and 0 < variance <= MAXDOUBLE)):
            raise Unsupported(f"outreg2 estimate or standard error for {name} is unavailable")
        se = math.sqrt(variance)
        result[name] = [f"{estimate:.{bd}f}{_star(estimate, se, df, stars)}", f"({se:.{sd}f})"]
    result[TITLE_KEY] = _column_title(it, e)
    result[FOOTERS[0]] = f"{int(observations):,}"
    result[FOOTERS[1]] = f"{r2:.{rd}f}"
    return result


def _render(columns, legend):
    # Keep old rows in order and insert newly encountered terms before the constant.
    terms = dict.fromkeys(term for column in columns for term in column if term not in FOOTERS + (TITLE_KEY,))
    if "_cons" in terms:
        terms["_cons"] = terms.pop("_cons")
    if (len(columns) + 1) * (2 * len(terms) + 3) > MAX_CELLS:
        raise Unsupported("outreg2 table is too large")
    # Model numbers first, then VARIABLES over each dependent variable.
    lines = [["", *(f"({i})" for i in range(1, len(columns) + 1))],
             ["VARIABLES", *(column[TITLE_KEY] for column in columns)]]
    for term in terms:
        estimates, errors = zip(*(column.get(term, ("", "")) for column in columns))
        lines.extend([[term, *estimates], ["", *errors]])
    lines.extend([footer, *(column[footer] for column in columns)] for footer in FOOTERS)

    # An ignorable RTF group stores the displayed columns so append works after
    # a restart without reading arbitrary Word tables or using a companion file.
    state = base64.b64encode(json.dumps(
        {"columns": columns, "legend": legend}, separators=(",", ":")).encode("ascii"))
    # The robust note and the legend belong to the first call; later appends keep them.
    header, body = render_table(lines, heading_rows=2, font_size=9, notes=(SE_NOTE, legend)).split(b"\n", 1)
    document = header + b"\n{\\*\\oseoutregtable " + state + b"}\n" + body
    if len(document) > MAX_DOCUMENT:
        raise Unsupported("outreg2 table is too large")
    return document


def _valid_column(column):
    if (not isinstance(column, dict) or "_cons" not in column or not all(key in column for key in FOOTERS)
            or not isinstance(column.get(TITLE_KEY), str) or not TITLE.fullmatch(column[TITLE_KEY])):
        return False
    observations, r2 = (column[key] for key in FOOTERS)
    if not (isinstance(observations, str) and re.fullmatch(r"[1-9][0-9]{0,2}(?:,[0-9]{3})*", observations)
            and isinstance(r2, str) and re.fullmatch(DECIMAL, r2)):
        return False
    return all(
        TERM.fullmatch(term) and isinstance(pair, list) and len(pair) == 2
        and all(isinstance(cell, str) for cell in pair)
        and COEFFICIENT.fullmatch(pair[0]) and STDERR.fullmatch(pair[1])
        for term, pair in column.items() if term not in FOOTERS + (TITLE_KEY,)
    )


def _prior_columns(path):
    refusal = "outreg2 append requires an intact table written by this engine"
    # lstat below rejects static symlinks on every platform. On platforms with
    # these flags the open also refuses swapped symlinks and never waits on a FIFO.
    with open(path, "rb", opener=lambda name, flags: os.open(
        name, flags | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    )) as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise Unsupported(refusal)
        original = stream.read(MAX_DOCUMENT + 1)
    if len(original) > MAX_DOCUMENT:
        raise Unsupported("outreg2 table is too large")
    match = STATE.match(original.partition(b"\n")[2])
    if match is None:
        raise Unsupported(refusal)
    try:
        state = json.loads(base64.b64decode(match[1], validate=True))
    except (ValueError, RecursionError):
        raise Unsupported(refusal) from None
    if not isinstance(state, dict) or state.keys() != {"columns", "legend"}:
        raise Unsupported(refusal)
    columns, legend = state["columns"], state["legend"]
    if (not isinstance(columns, list) or not columns or not all(map(_valid_column, columns))
            or not isinstance(legend, str) or not LEGEND.fullmatch(legend)
            or _render(columns, legend) != original):
        raise Unsupported(refusal)
    return columns, legend


@command("outreg2")
def cmd_outreg2(it, rest):
    if not any(key.lower() == "word" for key in parse_options(split_top(rest)[1] or "")):
        return outreg2_text.run(it, rest)
    name, append, digits, stars, legend = _arguments(rest)
    column = _fit_column(it, digits, stars)
    path = Path(path_of(it, name, authored=False))
    try:
        try:
            existing_mode = path.lstat().st_mode
        except FileNotFoundError:
            existing_mode = None
        if existing_mode is not None and not stat.S_ISREG(existing_mode):
            raise Unsupported("outreg2 requires a regular local file")
        if append and existing_mode is None:
            raise Unsupported("outreg2 append requires an existing table")
        columns, legend = _prior_columns(path) if append else ([], legend)
        write_output(path, _render([*columns, column], legend), replace=True)
    except OSError:
        raise StataError(f"outreg2 could not write {name}", 603) from None
    it.print(name)
    it.print("dir : seeout")
