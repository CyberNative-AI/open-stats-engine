"""Table-mode list, and validation for suppressed display commands."""
import re

from .. import missing as M
from ..errors import StataError, Unsupported
from ..fmt import fmt_any, gnum
from ..interp import command
from ..syntax import parse_standard, scan
from .data import row_mask
from .summ import NUMERIC_TAIL, NUMERIC_TAIL_MAX, _name_width, summary_name

POSITION = r"(?:[+-]?[0-9]+|f(?:irst)?|l(?:ast)?)"
RANGE = re.compile(rf"{POSITION}(?:\s*/\s*{POSITION})?")
OPTION = re.compile(r"[A-Za-z_][A-Za-z0-9_.]*")


def display_option_names(text):
    top_level = "".join(char if depth == 0 and not quoted else " "
                        for _, char, depth, quoted in scan(text))
    return OPTION.findall(top_level)


def check_display_arguments(it, parsed):
    if parsed.exp is not None or parsed.weight:
        raise Unsupported("display arguments with an assignment or weight")
    if parsed.if_ == "" or (parsed.in_ is not None and not RANGE.fullmatch(parsed.in_)):
        raise StataError("invalid syntax", 198)
    names = it.ds.expand_varlist(parsed.varlist.split())
    try:
        return names, row_mask(it, parsed)
    except OverflowError as error:
        raise StataError("invalid observation range", 198) from error


# Table-mode layout, read from the open logs: PKWF1G l.51 (string and numeric columns, missing dots, 48 rows),
# 9SGB7P l.191 and l.215 and G1UYL0 l.4884 (`in 1/N`), WV2UYI (`list` of every variable; one block of 229 rows
# with 3-digit observation numbers), 93GQFW (`if`, 10192551.log l.750 and 10192559.log l.1673).
# See docs/estimators/list.md.
OBS_WIDTH = 4         # "  1." ... "229.": the observation number, right-aligned, then " |"
SEPARATOR = 5         # a rule after every fifth listed row
MAX_OBS = 999         # without `if`, observation numbers of four digits are not witnessed
# Under `if` the number field is one wider than the largest listed number, never narrower than OBS_WIDTH, and
# the box starts one blank after it: 93GQFW l.1673 lists "  62." to "2376." in a field of 5 with 6 blanks
# before the box; l.750 lists "24." and "67." in the usual 4. Five-digit numbers are not witnessed.
# The field follows the listed numbers, not the dataset size: 9SGB7P 7066380.log l.191 lists `in 1/10` of a
# dataset with four-digit observation counts in the usual 4.
MAX_IF_OBS = 9999
MAX_NAME = 9          # a nine-character name shows whole (WV2UYI)
# Longer names: C1FNMU (do l.124, l.157) shows 13- and 23-character names over automatic %9.0g numbers
# no wider than 8, abbreviated in 8 columns by the summarize rule (shortest suffix unique among the
# dataset's columns). Names of 10-12 characters, wider cells and other formats are not witnessed.
ABBREV_MIN_NAME = 13
ABBREV_WIDTH = 8
# A numeric tail (summ.NUMERIC_TAIL: two or more final digits, at most one letter, four characters at most)
# stays whole, as in summarize at width 12. At width 8 the whole run shows wherever it is unique among the
# columns: C1FNMU l.124, and 8 of 8 such tabstat, pwcorr and corr labels in open logs from 2014 to 2021.
# Where it is not unique those logs fall back to a shorter suffix; that fallback has no list witness, so it
# refuses here. A lone final digit or a longer run also refuses.
LINE_GAP = 6          # a table 1-5 columns inside the line is refused (as for the coefficient table)
GENERAL_FORMAT = re.compile(r"%([1-9][0-9]{0,2})\.0g")
STRING_FORMAT = re.compile(r"%([1-9][0-9]{0,3})s")


def _cells(var, rows):
    """The text of each listed value of one variable, as the log shows it (no padding)."""
    if var.vlabel:
        raise Unsupported(f"list of {var.name}, which has a value label (labelled cells are not witnessed)")
    if var.isstr:
        spec = STRING_FORMAT.fullmatch(var.format)
        if var.type == "strL" or spec is None:
            raise Unsupported(f"list of string variable {var.name} with display format {var.format} "
                              "(only right-aligned %Ns is witnessed)")
        cells = [str(x) for x in var.data[rows]]
        if any(len(c) > int(spec[1]) or not c.isascii() or not c.isprintable() or c != c.strip()
               for c in cells):
            raise Unsupported(f"list of string variable {var.name} with a value wider than its format, "
                              "non-ASCII, or with leading or trailing blanks (not witnessed)")
        return cells
    if var.format == "%td":
        return [fmt_any(float(x), "%td").strip() for x in var.data[rows]]
    spec = GENERAL_FORMAT.fullmatch(var.format)
    if spec is None:
        raise Unsupported(f"list of {var.name} with display format {var.format} "
                          "(only automatic %w.0g is witnessed)")
    width = int(spec[1])
    cells = []
    for x in var.data[rows]:
        text = gnum(float(x), width)
        # %9.0g shows any value (G1UYL0, 7-digit floats); another width only where the value is a whole
        # number, which prints the same at every width it fits (PKWF1G, 9SGB7P)
        if "e" in text or (width != 9 and float(x) < M.SYSMISS and not float(x).is_integer()):
            raise Unsupported(f"list of {var.name} with display format {var.format} and a value "
                              f"that needs more than whole digits or an exponent (not witnessed)")
        cells.append(text)
    return cells


def _abbreviated_header(name, dataset_names, width=ABBREV_WIDTH):
    """The list header for a name longer than MAX_NAME: the summarize rule, except for a numeric tail."""
    tail = NUMERIC_TAIL.search(name)
    if tail is None or len(tail[0]) > NUMERIC_TAIL_MAX:
        if name[-1].isdigit():
            raise Unsupported(f"list header for variable {name}: a name ending in a lone digit or in more than "
                              f"{NUMERIC_TAIL_MAX} digits has no witnessed abbreviation")
        return summary_name(name, dataset_names, width, cmd="list")
    if not name.isascii():
        raise Unsupported(f"list: abbreviation of non-ASCII variable name {name}")
    keep = len(tail[0])
    for suffix in range(1, keep + 1):   # summary_name's loop, stopped at the whole tail
        prefix, end = name[:width - 1 - suffix], name[-suffix:]
        collisions = [other for other in dataset_names
                      if other != name and other.startswith(prefix) and other.endswith(end)]
        if suffix == keep and not collisions:
            return prefix + "~" + end
        if suffix == keep or any(_name_width(other) <= width for other in collisions):
            break
    raise Unsupported(f"list header for variable {name}: the whole numeric tail is not unique among the columns "
                      "(the shorter-suffix fallback has no list witness)")


def show_list(it, parsed):
    ds = it.ds
    if not parsed.varlist.strip():
        ds.require_complete_varlist("list")  # a variable we do not build would be missing from the table
    names = ds.expand_varlist(parsed.varlist.split()) if parsed.varlist.strip() else ds.names()
    if not names:
        raise Unsupported("list with no variables")
    if it.by is not None or it.by_rows is not None:
        raise Unsupported("list under by with output shown")
    ds.require_row_order("list with output shown")
    mask = row_mask(it, parsed)
    rows = [i for i, keep in enumerate(mask) if keep]
    if not rows:
        raise Unsupported("list of no observations (not witnessed)")
    if parsed.if_ is not None and parsed.in_ is not None:
        raise Unsupported("list with both if and in (not witnessed)")
    if parsed.if_ is None and rows[-1] + 1 > MAX_OBS:
        raise Unsupported(f"list reaching observation {rows[-1] + 1} (four-digit observation numbers are not "
                          "witnessed without if)")
    if rows[-1] + 1 > MAX_IF_OBS:
        raise Unsupported(f"list reaching observation {rows[-1] + 1} (five-digit observation numbers are not witnessed)")
    obs_width = max(OBS_WIDTH, len(str(rows[-1] + 1)) + 1)
    # Every open block starts at observation 1, so "a rule after every fifth listed row" and "a rule after
    # each observation number divisible by 5" agree there. Where a later start makes them disagree, refuse.
    by_listed = {k for k in range(1, len(rows)) if k % SEPARATOR == 0}
    by_number = {k for k in range(1, len(rows)) if rows[k] % SEPARATOR == 0}
    # Under `if` the rule follows the listed rows: C1FNMU l.124 lists observations 10-12 with no rule after 10;
    # 93GQFW 10192559.log l.1673 lists 11 rows with a rule after the 5th (1004.) and the 10th (2314.) and none
    # before 961., where a by-number rule would fall. `in` without `if` keeps the refusal: no block shows it.
    if parsed.if_ is None and by_listed != by_number:
        raise Unsupported(f"list in {rows[0] + 1}/{rows[-1] + 1}: where the rules go when the range starts "
                          "off a multiple of 5 is not witnessed")
    if len(set(names)) != len(names):
        raise Unsupported("list naming a variable twice")
    columns = []
    for name in names:
        var = ds.find(name)
        cells = _cells(var, rows)
        header = var.name
        if len(var.name) > MAX_NAME:
            if (len(var.name) < ABBREV_MIN_NAME or var.isstr or var.format != "%9.0g"
                    or max(len(c) for c in cells) > ABBREV_WIDTH):
                raise Unsupported(f"list header for variable {var.name} longer than {MAX_NAME} characters "
                                  "(abbreviation witnessed only for 13+ characters over %9.0g cells of 8 or fewer)")
            header = _abbreviated_header(var.name, ds.names())
        columns.append((header, cells, max([len(header)] + [len(c) for c in cells])))
    inner = 2 + sum(w for _, _, w in columns) + 3 * (len(columns) - 1)
    margin = obs_width + 1                       # five blanks before the box for numbers up to 999
    if margin + 1 + inner + 1 + LINE_GAP > it.linesize():
        raise Unsupported(f"list table {margin + 2 + inner} columns wide at linesize {it.linesize()} "
                          "(display mode, or a table close to the line, is not witnessed)")
    pad = " " * margin
    it.print("")
    it.print(f"{pad}+{'-' * inner}+")
    it.print(f"{pad}| " + "   ".join(name.rjust(w) for name, _, w in columns) + " |")
    it.print(f"{pad}|{'-' * inner}|")
    for k, row in enumerate(rows):
        if k and k % SEPARATOR == 0:
            it.print(f"{pad}|{'-' * inner}|")
        line = "   ".join(cells[k].rjust(w) for _, cells, w in columns)
        it.print(f"{str(row + 1) + '.':>{obs_width}} | {line} |")
    it.print(f"{pad}+{'-' * inner}+")


@command("list")
def cmd_list(it, rest):
    parsed = parse_standard(rest, using=False)
    if len(display_option_names(parsed.opt_text)) != len(parsed.options):
        raise Unsupported("repeated list options")
    for name, value in parsed.options.items():
        if name in {"clean", "noobs", "nolabel", "noheader"} and value is True:
            if it.quiet:
                continue
        elif name == "separator" and isinstance(value, str) and re.fullmatch(r"[0-9]+", value.strip()):
            if it.quiet:
                continue
        raise Unsupported(f"list option {name}" + ("" if it.quiet else " with output shown"))
    check_display_arguments(it, parsed)
    if not it.quiet:
        show_list(it, parsed)
