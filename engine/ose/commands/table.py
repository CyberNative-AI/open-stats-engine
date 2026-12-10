"""Frequency and mean tables in the legacy layout."""
import re
from collections import Counter
from textwrap import wrap

import numpy as np

from .. import missing as M
from ..dataset import to_float32
from ..errors import StataError, Unsupported
from ..fmt import fmt_num, gnum
from ..interp import command
from ..macro import NAME
from ..syntax import parse_options, parse_standard, split_top
from .data import row_mask
from .fmtconfirm import AUTOMATIC_INTEGER, require_integer_format
from .listing import check_display_arguments, display_option_names

BY = re.compile(r"by\(\s*(" + NAME.pattern + r")\s*\)")
MIN_STUB, MAX_STUB = 9, 26
FREQ_WIDTH = 11
# Content field: one width for every column, max(longest header, MIN_CELL).
# A rival rule, max(longest header, widest cell + 1), fits the same open
# blocks; where the two disagree the display refuses.
MIN_CELL, MAX_MEAN_NAME = 10, 8


@command("table")
def cmd_table(it, rest):
    if it.version is not None and it.version >= 17:
        raise Unsupported("table with version 17 or later")
    main, options = split_top(rest)
    if options is not None:
        names = display_option_names(options)
        keys = {"c", "contents"}.intersection(names)
        if keys:
            try:
                parsed_options = parse_options(options)
            except StataError as error:
                if it.quiet:
                    raise
                raise Unsupported(f"table contents syntax ({error.msg})") from error
            if len(names) != len(parsed_options):
                raise Unsupported("repeated table options")
            if it.quiet:
                return _quiet_contents(it, main, parsed_options, keys)
            return _visible_contents(it, main, parsed_options, keys)
    try:
        parsed = parse_standard(main, using=False)
    except StataError as error:
        raise Unsupported(f"table syntax ({error.msg})") from error
    if not NAME.fullmatch(parsed.varlist) or parsed.in_ is not None or parsed.weight or parsed.exp is not None:
        raise Unsupported("table requires one row variable, with optional if or by()")
    by = BY.fullmatch(options.strip()) if options is not None else None
    if options is not None and not by:
        raise Unsupported("table options other than by()")
    if parsed.if_ is not None and (by or not parsed.if_):
        raise Unsupported("table if requires a condition and no options")

    row = it.ds.find(parsed.varlist)
    group = it.ds.find(by[1]) if by else None
    if row.isstr or (group is not None and (group.isstr or group.vlabel)):
        raise Unsupported("table string variables or value-labelled by() groups")

    take = row_mask(it, parsed) & (row.data < M.SYSMISS)
    if group is not None:
        take &= group.data < M.SYSMISS
    rows = row.data[take]
    values = np.unique(rows)
    if not values.size:
        raise StataError("no observations", 2000)
    labels = it.ds.value_labels.get(row.vlabel, {})
    row_text = _level_text(row, values, labels)
    stub = max(MIN_STUB, max(map(len, row_text)))
    if stub > MAX_STUB or any(len(label) > stub for label in labels.values()):
        raise Unsupported("table row label wider than the evidenced stub")

    heading = row.label or row.name
    if group is None:
        frequencies = Counter((None, value) for value in rows)
        groups = [(None, None)]
    else:
        heading = f"{group.label or group.name} and {heading}"
        group_rows = group.data[take]
        levels = np.unique(group_rows)
        group_text = _level_text(group, levels, {})
        if any(len(label) > stub for label in group_text):
            raise Unsupported("table group heading wider than the stub")
        frequencies = Counter(zip(group_rows, rows))
        groups = zip(levels, group_text)

    if (not heading.isascii() or not heading.isprintable()
            or any(len(word) > stub for word in heading.split())):
        raise Unsupported("table heading that cannot wrap at word boundaries")
    headings = wrap(heading, stub, break_long_words=False, break_on_hyphens=False)
    if not headings or len(headings) > 4:
        raise Unsupported("table heading outside the evidenced line count")
    if max(frequencies.values()) >= 1000:
        raise Unsupported("table frequency of 1,000 or more (display format unwitnessed)")

    left_rule = "-" * (stub + 1)
    right_rule = "-" * FREQ_WIDTH
    rule = left_rule + "+" + right_rule
    border = left_rule + "-" + right_rule
    it.print()
    it.print(border)
    for head in headings[:-1]:
        it.print(f"{head:<{stub}} |")
    final = headings[-1]
    if group is None and len(headings) == 1:
        final = final.rjust(stub)
    it.print(f"{final:<{stub}} |{'Freq.':>{FREQ_WIDTH}}")
    for level, group_label in groups:
        it.print(rule)
        if group_label is not None:
            it.print(f"{group_label:<{stub}} |")
        for value, label in zip(values, row_text):
            frequency = str(frequencies[level, value] or "")
            it.print(f"{label:>{stub}} |{frequency:>{FREQ_WIDTH}}")
    it.print(border)


def _visible_contents(it, main, options, keys):
    if len(keys) != 1:
        raise Unsupported("table cannot combine c() and contents()")
    extra = options.keys() - keys
    if extra:
        raise Unsupported(f"table contents options: {', '.join(sorted(extra))}")
    if it.by is not None:
        raise Unsupported("table contents with a by prefix")

    contents = options[next(iter(keys))]
    if not isinstance(contents, str) or not contents.strip():
        raise Unsupported("table requires one or more contents statistics")
    terms = iter(contents.split())
    columns = []
    for stat in terms:
        if stat != "mean":
            raise Unsupported(f"table contents statistic {stat}")
        name = next(terms, "")
        if not NAME.fullmatch(name):
            raise Unsupported("table contents mean requires a variable name")
        col = it.ds.find(name)
        if col.isstr:
            raise Unsupported(f"table contents string variable {col.name}")
        if col.type == "double":
            raise Unsupported(f"table contents double source {col.name}")
        columns.append(col)

    try:
        parsed = parse_standard(main, using=False)
    except StataError as error:
        raise Unsupported(f"table contents syntax ({error.msg})") from error
    if parsed.weight:
        raise Unsupported("table contents weights")
    if not NAME.fullmatch(parsed.varlist) or parsed.exp is not None:
        raise Unsupported("table contents requires one row variable")
    row = it.ds.find(parsed.varlist)
    if row.isstr or row.vlabel:
        raise Unsupported("table contents string or value-labelled row variable")
    if not AUTOMATIC_INTEGER.fullmatch(row.format):
        raise Unsupported(f"table contents row display format {row.format}")

    _, take = check_display_arguments(it, parsed)
    take &= row.data < M.SYSMISS
    levels, groups = np.unique(row.data[take], return_inverse=True)
    if not levels.size:
        raise StataError("no observations", 2000)
    row_text = [fmt_num(level, row.format).strip() for level in levels]
    heading = row.label or row.name
    headers = [f"mean({col.name})" for col in columns]
    if (len(heading) > MIN_STUB or not heading.isascii() or not heading.isprintable()
            or any(len(text) > MIN_STUB for text in row_text)
            or any(len(col.name) > MAX_MEAN_NAME for col in columns)):
        raise Unsupported("table contents headings or levels outside the evidenced widths")
    if len(set(row_text)) != len(row_text):
        raise Unsupported("table contents row levels with identical display text")

    cells = [_mean_cells(col, take, groups, levels.size) for col in columns]
    longest = max(len(header) for header in headers)
    width = max(longest, MIN_CELL)
    widest = max(len(cell) for column in cells for cell in column)
    if width != max(longest, widest + 1):
        raise Unsupported("table contents cell width rule not witnessed for short headers")
    tail_width = (width + 2) * len(columns) - 1
    border = "-" * (MIN_STUB + 2 + tail_width)
    separator = "-" * (MIN_STUB + 1) + "+" + "-" * tail_width
    it.print()
    it.print(border)
    it.print(_contents_line(heading, headers, width))
    it.print(separator)
    for label, values in zip(row_text, zip(*cells)):
        it.print(_contents_line(label, values, width))
    it.print(border)


def _mean_cells(col, take, groups, size):
    data = col.data[take]
    present = data < M.SYSMISS
    ids = groups[present]
    counts = np.bincount(ids, minlength=size)
    totals = np.bincount(ids, weights=data[present], minlength=size)
    means = totals[counts > 0] / counts[counts > 0]
    # Validate both the arithmetic cell and the float-rounded display cell.
    rounded = to_float32(means)
    if np.any((means < 0) | (means >= 100) | (rounded >= 100)):
        raise Unsupported(f"table contents cell outside [0, 100) for {col.name}")
    text = [gnum(value, 9) for value in rounded]
    if col.type != "float" and text != [gnum(value, 9) for value in means]:
        # Float rounding is witnessed for float sources only.
        raise Unsupported(f"table contents mean of {col.type} {col.name} needs float rounding")
    formatted = iter(text)
    return [next(formatted) if count else "" for count in counts]


def _contents_line(stub, cells, width):
    return f"{stub:>{MIN_STUB}} | " + "  ".join(f"{cell:>{width}}" for cell in cells)


def _quiet_contents(it, main, options, keys):
    if (len(keys) != 1 or options.keys() - keys - {"row", "col"}
            or any(options.get(flag, True) is not True for flag in ("row", "col"))):
        raise Unsupported("table contents options other than row or col")
    contents = options[next(iter(keys))]
    if not isinstance(contents, str) or not contents.strip():
        raise Unsupported("table requires one or more contents statistics")

    names = []
    terms = iter(contents.split())
    for stat in terms:
        if stat == "freq":
            continue
        if stat not in {"sum", "mean", "sd", "min", "max", "count", "n"}:
            raise Unsupported(f"table contents statistic {stat}")
        name = next(terms, "")
        if not NAME.fullmatch(name):
            raise Unsupported(f"table contents {stat} requires a variable name")
        names.append(name)

    parsed = parse_standard(main, using=False)
    if not parsed.varlist:
        raise StataError("varlist required", 100)
    check_display_arguments(it, parsed)
    for name in names:
        it.ds.find(name)


def _level_text(var, values, labels):
    if np.any(values != np.floor(values)):
        raise Unsupported("table of non-integer values")
    unlabelled = [value for value in values if int(value) not in labels]
    if unlabelled:
        require_integer_format(var, unlabelled, "table", render_width=MIN_STUB)
        if any(len(str(int(value))) >= MIN_STUB for value in unlabelled):
            raise Unsupported("table with wide unlabelled integer values")
    text = [labels.get(int(value), str(int(value))) for value in values]
    if any(not label.isascii() or not label.isprintable() for label in text):
        raise Unsupported("table level text outside the evidenced character layout")
    return text
