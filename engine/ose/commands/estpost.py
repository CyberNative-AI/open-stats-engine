"""Post summary statistics and one-way counts for esttab."""

import re

import numpy as np

from .. import missing as M
from ..errors import StataError, Unsupported
from ..fmt import fmt_num, gnum
from ..headings import abbrev_heading
from ..interp import command
from ..syntax import parse_standard
from ..table import NAMEW, abbrev
from .data import row_mask
from .summ import moments
from .tab import codes, value_text


STAT_KEYS = ("count", "mean", "sd", "min", "max")
SUMMARY_KEYS = ("count", "sum_w", "mean", "Var", "sd", "min", "max", "sum")
CELL_WIDTH = 10
GROUPED_STATS = {"n": "N", "mean": "mean", "sd": "sd", "semean": "se(mean)", "min": "min", "max": "max", "sum": "sum"}
STAT_OPTIONS = {"stat", "stats", "statistics"}
COLUMN_OPTIONS = {"columns", "col"}
# Ungrouped statistics, as the open logs print them: header text, and the layout each is witnessed in.
UNGROUPED_STATS = {"n": ("N",), "mean": ("mean",), "sd": ("sd",), "semean": ("se(mean)",), "min": ("min",), "max": ("max",)}
DEFAULT_LAYOUT_STATS = ("n", "mean", "sd")  # the statistics whose row text an open log shows with variables as columns
DEFAULT_STUB = 8
PANEL_LINESIZE = 170  # the one line width at which an open log shows a table split into panels


def _matrix_row(label, cells):
    return f"{label:>{NAMEW}} |" + "".join(f"{cell:>{CELL_WIDTH}} " for cell in cells)


def _variable_rows(it, tokens, command_name, width=NAMEW):
    names = it.ds.expand_varlist(tokens.split())
    labels = [abbrev(name, width) for name in names]
    if not names or any(not name.isascii() for name in names) or len(set(labels)) != len(labels):
        raise Unsupported(f"{command_name} requires distinct ASCII variable labels in the table")
    return names, labels


@command("tabstat")
def cmd_tabstat(it, rest):
    """Print a standalone table of summary statistics."""
    p = parse_standard(rest)
    if _summary_panels_form(it, p):
        return _summary_tabstat(it, p)
    grouped = "by" in p.options
    for present, qualifier in (
        (p.weight, "weights"),
        (it.by is not None or it.by_rows is not None, "a by prefix"),
        (p.exp is not None, "an expression"), (p.using is not None, "using"),
    ):
        if present:
            raise Unsupported(f"tabstat with {qualifier}")
    if grouped:
        return _grouped_tabstat(it, p)
    stats, variables_as_columns = _ungrouped_tabstat_options(it, p)
    if variables_as_columns:
        return _default_layout_tabstat(it, p, stats)

    names, labels = _variable_rows(it, p.varlist, "tabstat")
    mask = row_mask(it, p)
    rows = []
    for name, label in zip(names, labels):
        variable = it.ds.find(name)
        if variable.isstr:
            raise Unsupported("tabstat with a string variable")
        x = variable.data[mask & (variable.data < M.SYSMISS)]
        rows.append([label, *_ungrouped_tabstat_cells(x, stats)])
    columns = len(stats)
    split_rule = "-" * (NAMEW + 1) + "+" + "-" * (CELL_WIDTH * columns)
    if len(split_rule) > it.linesize() - 10:
        raise Unsupported("tabstat table needs more than one panel")
    # One wording for every statistics list, the older release's: lowercase `variable` and names. Census
    # (counts only): about 520 tabstat header lines print it, about 13 print a newer capitalised form, and
    # the newer form is witnessed for N, mean, sd, min and max only. The grouped table already prints it.
    # Decisions, tabstat wording (2026-12-03).
    heading, headers = "variable", tuple(UNGROUPED_STATS[stat][0] for stat in stats)
    it.print()
    it.print(f"{heading:>{NAMEW}} |" + "".join(f"{key:>{CELL_WIDTH}}" for key in headers))
    it.print(split_rule)
    for label, *cells in rows:
        it.print(f"{label:>{NAMEW}} |" + "".join(f"{cell:>{CELL_WIDTH}}" for cell in cells))
    it.print("-" * (NAMEW + 2 + CELL_WIDTH * columns))


def _ungrouped_tabstat_options(it, p):
    """The statistics to print, in order."""
    stat_options = STAT_OPTIONS & p.options.keys()
    column_options = COLUMN_OPTIONS & p.options.keys()
    for option in p.options:
        if option not in STAT_OPTIONS | COLUMN_OPTIONS:
            raise Unsupported(f"tabstat: option {option} has no witnessed layout")
    if len(stat_options) != 1 or len(column_options) > 1:
        raise Unsupported("tabstat requires one stats() option")
    requested = p.options[next(iter(stat_options))]
    if not isinstance(requested, str) or not requested.split():
        raise Unsupported("tabstat requires a stats() list")
    stats = requested.lower().split()
    for stat in stats:
        if stat not in UNGROUPED_STATS:
            raise Unsupported(f"tabstat statistic {stat} has no witnessed layout")
    if len(set(stats)) != len(stats):
        raise Unsupported("tabstat with a repeated statistic has no witnessed layout")
    if len(stats) < 2:
        raise Unsupported("tabstat with one statistic has no witnessed layout")
    columns = p.options[next(iter(column_options))] if column_options else None
    if columns is not None and (not isinstance(columns, str) or columns.strip().lower() not in ("s", "stat", "statistics")):
        raise Unsupported("tabstat columns() other than statistics has no witnessed layout")
    # Several variables without columns(statistics) print the statistics down the side (MBPNVO do l.142).
    return stats, columns is None and len(it.ds.expand_varlist(p.varlist.split())) != 1


def _default_layout_tabstat(it, p, stats):
    """`tabstat v1 v2 ... [if] [in], stats(list)`: statistics as rows, variables as columns.

    Witness (open MBPNVO log, six tables, `mean sd` and `mean sd N`): a stub 8 wide, right-aligned, headed `stats`,
    then ` |`; each variable is a column 10 wide whose heading is its name cut to 8 as in the grouped table; the
    rule under the header is 9 dashes, `+` and 10 per variable, the closing rule 10 plus 10 per variable; cells
    are in `%9.0g` and the count is a whole number. Nothing in the open logs shows a split into panels, or the
    row text of `min`, `max` and `semean` in this layout, so those are refused.
    """
    for stat in stats:
        if stat not in DEFAULT_LAYOUT_STATS:
            raise Unsupported(f"tabstat with several variables and statistic {stat}: no open log prints its "
                              "row in this layout")
    names = it.ds.expand_varlist(p.varlist.split())
    if any(not name.isascii() for name in names):
        raise Unsupported("tabstat requires ASCII variable names")
    variables = [it.ds.find(name) for name in names]
    if any(variable.isstr for variable in variables):
        raise Unsupported("tabstat with a string variable")
    headings = _grouped_headings(it, names, "tabstat")
    if len(variables) > (it.linesize() - 10 - (DEFAULT_STUB + 2)) // CELL_WIDTH:
        raise Unsupported("tabstat table needs more than one panel")
    mask = row_mask(it, p)
    columns = []
    for variable in variables:
        x = variable.data[mask & (variable.data < M.SYSMISS)]
        if x.size < 2:
            # A variable with no or one observation prints a missing sd or mean, which no open log shows here.
            raise Unsupported("tabstat variable with fewer than two observations in the sample")
        cells = _ungrouped_tabstat_cells(x, stats)
        columns.append(cells)

    def row(stub, cells):
        return f"{stub:>{DEFAULT_STUB}} |" + "".join(f"{cell:>{CELL_WIDTH}}" for cell in cells)

    split_rule = "-" * (DEFAULT_STUB + 1) + "+" + "-" * (CELL_WIDTH * len(variables))
    it.print()
    it.print(row("stats", headings))
    it.print(split_rule)
    for stat, cells in zip(stats, zip(*columns)):
        it.print(row(UNGROUPED_STATS[stat][0], cells))
    it.print("-" * len(split_rule))


def _ungrouped_tabstat_cells(x, stats):
    with np.errstate(over="ignore", invalid="ignore"):
        count, mean, variance = moments(x)
        sd = np.sqrt(variance) if count > 1 else M.SYSMISS
        values = {
            "n": float(count), "mean": mean, "sd": sd,
            "semean": sd / np.sqrt(count) if count > 1 else M.SYSMISS,
            "min": x.min() if count else M.SYSMISS, "max": x.max() if count else M.SYSMISS,
        }
    cells = []
    for stat in stats:
        value = values[stat]
        if value != M.SYSMISS and not -M.MAXDOUBLE <= value <= M.MAXDOUBLE:
            raise Unsupported(f"tabstat {stat} outside the numeric range")
        cells.append(str(count) if stat == "n" else gnum(value, 9))
    return cells


SUMMARY_STATS = ["n", "mean", "sd", "min", "max"]
SUMMARY_COLUMN = 11
SUMMARY_STUB = 8
# Nine 11-wide cells after the 10-wide stub make a 109-column panel; a tenth would need 120. PMKHRH's two author
# tables split at nine variables per panel at printed width 116 (no `set`, header rule 116), and the last panel is
# as wide as its own cells. The split boundaries are unwitnessed, so accept a width only where an off-by-one in
# either direction would still give nine: 110 to 118.
SUMMARY_CAPACITY = 9
SUMMARY_WIDTHS = range(110, 119)


def _summary_panels_form(it, p):
    """tabstat varlist [if] [in], stats(N mean sd min max) format(%x.yf): variables as columns, statistics as rows."""
    stat_keys = STAT_OPTIONS & p.options.keys()
    if (len(stat_keys) != 1 or set(p.options) != {*stat_keys, "format"} or p.weight or p.exp is not None
            or p.using is not None or it.by is not None or it.by_rows is not None):
        return False
    stats = p.options[next(iter(stat_keys))]
    return isinstance(stats, str) and stats.lower().split() == SUMMARY_STATS


def _summary_tabstat(it, p):
    number_format = p.options["format"]
    if not isinstance(number_format, str) or not re.fullmatch(r"%([1-9]|10)\.[0-8]f", number_format.strip()):
        raise Unsupported("tabstat format requires a fixed-decimal format that fits a table cell")
    number_format = number_format.strip()
    names, labels = _variable_rows(it, p.varlist, "tabstat", width=SUMMARY_STUB)
    variables = [it.ds.find(name) for name in names]
    if any(variable.isstr for variable in variables):
        raise Unsupported("tabstat with a string summary variable")
    if it.width() not in SUMMARY_WIDTHS:
        raise Unsupported("tabstat panels are witnessed only at a printed width of 110 to 118")
    mask = row_mask(it, p)
    if not mask.any():
        raise StataError("no observations", 2000)

    columns = []
    for variable in variables:
        values = variable.data[mask]
        values = values[values < M.SYSMISS]
        # An empty or one-observation variable prints missing cells in a layout no log witnesses.
        if values.size < 2:
            raise Unsupported("tabstat variable with fewer than two observations in the sample")
        with np.errstate(over="ignore", invalid="ignore"):
            count, mean, variance = moments(values)
            sd = np.sqrt(variance)
        if not (-M.MAXDOUBLE <= mean <= M.MAXDOUBLE and 0 <= sd <= M.MAXDOUBLE):
            raise Unsupported("tabstat moments outside the numeric range")
        cells = [fmt_num(float(value), number_format).strip() for value in (count, mean, sd, values.min(), values.max())]
        if any(len(cell) >= SUMMARY_COLUMN for cell in cells):
            raise Unsupported("tabstat result wider than a table cell")
        columns.append(cells)

    def row(stub, cells):
        return f"{stub:>{SUMMARY_STUB}} |" + "".join(f"{cell:>{SUMMARY_COLUMN}}" for cell in cells)

    for start in range(0, len(labels), SUMMARY_CAPACITY):
        panel = slice(start, start + SUMMARY_CAPACITY)
        width = SUMMARY_COLUMN * len(labels[panel])
        it.print()
        it.print(row("Stats", labels[panel]))
        it.print("-" * (SUMMARY_STUB + 1) + "+" + "-" * width)
        for stat, cells in zip(("N", "Mean", "SD", "Min", "Max"), zip(*columns[panel])):
            it.print(row(stat, cells))
        it.print("-" * (SUMMARY_STUB + 2 + width))


def _grouped_tabstat(it, p):
    for option in p.options:
        if option not in STAT_OPTIONS | {"by", "format"}:
            raise Unsupported(f"tabstat by(): option {option} has no witnessed layout")
    stats, number_format = _grouped_tabstat_options(p.options)
    by = p.options["by"]
    if not isinstance(by, str) or len(by.split()) != 1:
        raise Unsupported("tabstat requires by() with one variable")
    group = it.ds.find(by.strip())
    if group.isstr:
        raise Unsupported("tabstat by() with a string variable")
    names = it.ds.expand_varlist(p.varlist.split())
    if not names or any(not name.isascii() for name in names):
        raise Unsupported("tabstat by() requires ASCII variable names")
    variables = [it.ds.find(name) for name in names]
    if any(variable.isstr for variable in variables):
        raise Unsupported("tabstat with a string summary variable")
    if not group.name.isascii():
        raise Unsupported("tabstat by() with a non-ASCII name")
    if len(group.name) > 16:
        raise Unsupported("tabstat by() with a group name longer than 16 characters has no witnessed layout")

    variables_as_columns = len(variables) > 1
    if variables_as_columns:
        if len(stats) != 1:
            raise Unsupported("tabstat by() with several variables and statistics has no witnessed layout")
        if stats[0] == GROUPED_STATS["semean"]:
            raise Unsupported("tabstat by() with several variables and semean has no witnessed title")
        headers = _grouped_headings(it, names)
        title = f"Summary statistics: {stats[0]}"
        by_indent = "  "
    else:
        headers = stats
        title = f"Summary for variables: {names[0]}"
        by_indent = "     "

    if not len(group.data):
        raise StataError("no observations", 2000)
    # The qualifier picks the rows first: the groups, every group's row and the Total row all see only those.
    # A row whose group code is missing is in no group and not in Total: the open log's selected rows number
    # 11036, 5402 of them with a missing code, and its Total counts 5634 = 11036 - 5402.
    mask = row_mask(it, p) & (group.data < M.SYSMISS)
    if not mask.any():
        raise Unsupported("tabstat by() with no row left by the qualifier and the group codes has no witnessed output")
    groups = group.data[mask]
    if np.any(groups != np.floor(groups)):
        raise Unsupported("tabstat by() with noninteger group values")
    levels, counts = np.unique(groups, return_counts=True)
    dropped = _dropped_levels(group.data, levels)
    if group.vlabel:
        table = it.ds.value_labels.get(group.vlabel, {})
        if any(level not in table for level in levels):
            raise Unsupported("tabstat by() with a group code that has no value label")
        labels = [table[level][:16] for level in levels]
        # Cut and padding are counted in characters; no open witness has a non-ASCII label.
        if any(not label.isascii() for label in labels):
            raise Unsupported("tabstat by() with a non-ASCII value label has no witnessed layout")
    else:
        labels = [str(int(level)) for level in levels]
        if any(len(label) > 16 for label in labels):
            raise Unsupported("tabstat by() with a long group value")

    if dropped.size:
        # A group the qualifier removed entirely: whether its text still counts toward the column width is not
        # witnessed, so refuse when it would change the width.
        hidden = [it.ds.value_labels.get(group.vlabel, {}).get(level, str(int(level)))[:16] if group.vlabel
                  else str(int(level)) for level in dropped]
        if max(len(text) for text in hidden) > max(len(group.name), len("Total"), *(len(label) for label in labels), 8):
            raise Unsupported("tabstat by() with a removed group wider than the table has no witnessed layout")
    width = max(len(group.name), len("Total"), *(len(label) for label in labels))
    if not variables_as_columns and width < 8 and group.vlabel:
        # Census (10 logs): a statistics-as-columns table of unlabelled numeric codes pads to 8 (33 of 33 tables);
        # one with value labels takes the widest text with no floor (26 of 26). Only the padded form is built.
        raise Unsupported("tabstat by() with a value-labelled group column narrower than 8 has no witnessed layout here")
    width = max(width, 8)
    panel_size = (it.linesize() - 10 - (width + 2)) // CELL_WIDTH
    starts = range(0, len(headers), max(panel_size, 1))
    if panel_size < 1 or (len(starts) > 1 and (len(starts) > 2 or it.linesize() != PANEL_LINESIZE)):
        raise Unsupported("tabstat by() table needs a panel break that no open log shows")
    group_label = group.label
    group_heading = f"{group.name} ({group_label})" if group_label else group.name

    order = np.argsort(groups, kind="stable")
    splits = counts.cumsum()[:-1]
    columns = []
    for variable in variables:
        data = variable.data[mask]
        samples = [*np.split(data[order], splits), data]
        rows = [_grouped_tabstat_cells(sample, stats, number_format) for sample in samples]
        columns.extend(zip(*rows))

    def row(label, cells):
        return f"{label:>{width}} |" + "".join(f"{cell:>{CELL_WIDTH}}" for cell in cells)

    it.print()
    it.print_wrapped(title)
    it.print_wrapped(f"{by_indent}by categories of: {group_heading}")
    rows = list(zip(*columns))
    for start in starts:
        part = slice(start, start + panel_size)
        split_rule = "-" * (width + 1) + "+" + "-" * (CELL_WIDTH * len(headers[part]))
        it.print()
        it.print(row(group.name, headers[part]))
        it.print(split_rule)
        for label, cells in zip(labels, rows[:-1]):
            it.print(row(label, cells[part]))
        it.print(split_rule)
        it.print(row("Total", rows[-1][part]))
        it.print("-" * len(split_rule))


def _dropped_levels(codes, kept):
    """Whole-number group codes present in the data that the qualifier left out, sorted."""
    present = np.unique(codes[(codes < M.SYSMISS) & (codes == np.floor(codes))])
    return present[~np.isin(present, kept)]


def _grouped_headings(it, names, form="tabstat by()"):
    """Column headings of a tabstat at width 8 (grouped, or statistics down the side), or Unsupported.

    A heading depends on which variables the abbreviation must tell apart. Counting every variable in memory and
    counting only the columns of this table can give different headings; the open log fits both, so a name where
    they differ has no witnessed form.
    """
    in_memory = [abbrev_heading(name, it.ds.names(), 8) for name in names]
    in_table = [abbrev_heading(name, names, 8) for name in names]
    if in_memory != in_table:
        raise Unsupported(f"{form} heading depends on whether other variables in memory are counted")
    if len(set(in_memory)) != len(in_memory):
        raise Unsupported(f"{form} requires distinct variable headings in the table")
    return in_memory


def _grouped_tabstat_options(options):
    stat_options = STAT_OPTIONS & options.keys()
    if len(stat_options) > 1:
        raise Unsupported("tabstat by() requires one statistics option")
    requested = options[next(iter(stat_options))] if stat_options else "mean"
    stats = requested.lower().split() if isinstance(requested, str) else []
    if not stats or any(stat not in GROUPED_STATS for stat in stats):
        raise Unsupported("tabstat by() supports N, mean, sd, semean, min, max and sum")
    number_format = options.get("format", "%9.0g")
    if "format" in options:
        if not isinstance(number_format, str) or not re.fullmatch(r"%([1-9]|10)\.[0-8]f", number_format.strip()):
            raise Unsupported("tabstat by() format requires a fixed-decimal format that fits a table cell")
        number_format = number_format.strip()
    return [GROUPED_STATS[stat] for stat in stats], number_format


def _grouped_tabstat_cells(values, stats, number_format):
    values = values[values < M.SYSMISS]
    cells = []
    with np.errstate(over="ignore", invalid="ignore"):
        for stat in stats:
            if stat == "N":
                cell = str(values.size)
            else:
                result = _grouped_tabstat_value(values, stat)
                if result is not None and not -M.MAXDOUBLE <= result <= M.MAXDOUBLE:
                    raise Unsupported(f"tabstat {stat} outside the numeric range")
                cell = fmt_num(M.SYSMISS if result is None else result, number_format).strip()
            # Every witnessed cell leaves at least one blank before the next column.
            if len(cell) >= CELL_WIDTH:
                raise Unsupported("tabstat by() result wider than a table cell")
            cells.append(cell)
    return cells


def _grouped_tabstat_value(values, stat):
    if stat == "sum":
        return values.sum()
    if not values.size or (stat in ("sd", "se(mean)") and values.size == 1):
        return None
    if stat == "sd":
        return np.sqrt(moments(values)[2])
    if stat == "se(mean)":
        return np.sqrt(moments(values)[2]) / np.sqrt(values.size)
    return getattr(values, stat)()


@command("estpost")
def cmd_estpost(it, rest):
    parts = rest.split(None, 1)
    if len(parts) != 2:
        raise Unsupported("estpost requires a subcommand and varlist")
    sub = parts[0].lower()
    p = parse_standard(parts[1])
    if sub == "tabstat":
        return _tabstat(it, p)
    if sub in ("sum", "summ", "summarize", "tab", "tabulate"):
        if (p.weight or p.exp is not None or p.using is not None or p.if_ is not None
                or p.in_ is not None or it.by is not None or it.by_rows is not None or p.options):
            raise Unsupported(f"estpost {sub} qualifiers and options")
        return _tabulate(it, p) if sub.startswith("tab") else _summarize(it, p)
    raise Unsupported(f"estpost {sub}")


def _tabstat(it, p):
    stats = p.options.get("statistics")
    columns = p.options.get("columns")
    if (p.weight or p.exp is not None or p.using is not None or it.by is not None or it.by_rows is not None
            or set(p.options) != {"statistics", "columns"}
            or not isinstance(stats, str) or stats.split() != ["N", "mean", "sd", "min", "max"]
            or not isinstance(columns, str) or columns.strip() != "stat"):
        raise Unsupported("estpost tabstat requires statistics(N mean sd min max) columns(stat)")

    names, labels = _variable_rows(it, p.varlist, "estpost tabstat")

    mask = row_mask(it, p)
    values = []
    table = [_matrix_row("", [f"e({key})" for key in STAT_KEYS]),
             "-" * (NAMEW + 1) + "+" + "-" * ((CELL_WIDTH + 1) * len(STAT_KEYS))]
    for name, label in zip(names, labels):
        variable = it.ds.find(name)
        if variable.isstr:
            raise Unsupported("estpost tabstat with a string variable")
        x = variable.data[mask & (variable.data < M.SYSMISS)]
        with np.errstate(over="ignore", invalid="ignore"):
            count, mean, variance = moments(x)
        sd = np.sqrt(variance) if count > 1 else M.SYSMISS
        if (count and not -M.MAXDOUBLE <= mean <= M.MAXDOUBLE
                or count > 1 and not 0 <= sd <= M.MAXDOUBLE):
            raise Unsupported("estpost tabstat moments outside the numeric range")
        low, high = (x.min(), x.max()) if count else (M.SYSMISS, M.SYSMISS)
        values.append((count, mean, sd, low, high))
        table.append(_matrix_row(label, [str(count), *(gnum(value, 9) for value in (mean, sd, low, high))]))

    _post(it, "tabstat", names, STAT_KEYS, values)
    it.print()
    it.print("Summary statistics: " + " ".join(STAT_KEYS))
    it.print_wrapped("     for variables: " + " ".join(names))
    it.print()
    for line in table:
        it.print(line)


def _post(it, subcommand, names, keys, rows, **extra):
    matrices = np.asarray(rows, dtype=float).T
    posted = {key: matrices[i:i + 1].copy() for i, key in enumerate(keys)}
    if "b" in posted:
        posted["_b"] = posted.pop("b").ravel()
    it.e = {"cmd": "estpost", "_subcommand": subcommand, "_colnames": names, **extra,
            **posted}


def _matrix_rule(columns):
    return "-" * (NAMEW + 1) + "+" + "-" * ((CELL_WIDTH + 1) * columns)


def _summarize(it, p):
    """Default unweighted summary, on each variable's nonmissing observations."""
    names, labels = _variable_rows(it, p.varlist, "estpost summarize")
    rows = []
    export_labels = []
    for name in names:
        variable = it.ds.find(name)
        if variable.isstr:
            raise Unsupported("estpost summarize with a string variable")
        x = variable.data[variable.data < M.SYSMISS]
        with np.errstate(over="ignore", invalid="ignore"):
            count, mean, variance = moments(x)
            total = float(x.sum())
            sd = np.sqrt(variance) if count > 1 else M.SYSMISS
        if (not -M.MAXDOUBLE <= total <= M.MAXDOUBLE
                or count and not -M.MAXDOUBLE <= mean <= M.MAXDOUBLE
                or count > 1 and not 0 <= variance <= M.MAXDOUBLE):
            raise Unsupported("estpost summarize moments outside the numeric range")
        lo, hi = (x.min(), x.max()) if count else (M.SYSMISS, M.SYSMISS)
        rows.append((count, count, mean, variance, sd, lo, hi, total))
        export_labels.append(variable.label or name)
    _post(it, "summarize", names, SUMMARY_KEYS, rows, _labels=export_labels)

    # AZEOHU log 2753813:754–772 fits eight cells at width 120.
    # 9N6PBH log 13891995:3628–3648 fits six at width 90 after set.
    per_panel = max(1, (it.width() - NAMEW - 2) // (CELL_WIDTH + 1))
    for start in range(0, len(SUMMARY_KEYS), per_panel):
        panel = slice(start, start + per_panel)
        keys = SUMMARY_KEYS[panel]
        it.print()
        it.print(_matrix_row("", [f"e({key})" for key in keys]))
        it.print(_matrix_rule(len(keys)))
        for label, row in zip(labels, rows):
            it.print(_matrix_row(label, [gnum(value, 9) for value in row[panel]]))


def _category_label(name):
    # AZEOHU log 2753813:831 preserves the two-digit suffix after the tilde.
    suffix = re.search(r"[0-9]+$", name)
    if len(name) > NAMEW and suffix:
        tail = suffix[0][-(NAMEW - 2):]
        return name[:NAMEW - len(tail) - 1] + "~" + tail
    return abbrev(name)


def _tabulate(it, p):
    names = p.varlist.split()
    if len(names) != 1:
        raise Unsupported("estpost tabulate requires one variable")
    variable = it.ds.find(names[0])
    if variable.isstr:
        raise Unsupported("estpost tabulate with a string variable")
    data = variable.data
    values, indices = codes(data, np.ones(len(data), dtype=bool), missing=False)
    if not values:
        raise StataError("no observations", 2000)
    counts = np.bincount(indices[indices >= 0], minlength=len(values))
    total = int(counts.sum())
    value_labels = it.ds.value_labels.get(variable.vlabel)
    full = [value_text(value, variable, value_labels, nolabel=False) for value in values]
    names = ["_".join(label.split()) for label in full] + ["Total"]
    labels = [_category_label(name) for name in names]
    if len(set(labels)) != len(labels) or any(not name.isascii() for name in [variable.name, *labels]):
        raise Unsupported("estpost tabulate requires distinct ASCII labels in the matrix table")
    rows = list(zip(counts, 100.0 * counts / total, 100.0 * counts.cumsum() / total))
    rows.append((total, 100.0, M.SYSMISS))
    keys = ("b", "pct", "cumpct")
    _post(it, "tabulate", names, keys, rows, _labels=[*full, "Total"], N=float(total))

    # AZEOHU log 2753813:793–833 pins the category labels and the blank cumulative total.
    it.print()
    it.print(_matrix_row(abbrev(variable.name), [f"e({key})" for key in keys]))
    it.print(_matrix_rule(len(keys)))
    for label, row in zip(labels[:-1], rows[:-1]):
        it.print(_matrix_row(label, [gnum(value, 9) for value in row]))
    it.print(_matrix_rule(len(keys)))
    it.print(_matrix_row("Total", [gnum(total, 9), "100", ""]))
