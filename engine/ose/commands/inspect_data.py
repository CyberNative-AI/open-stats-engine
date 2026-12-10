"""Metadata and numeric summaries witnessed in the 9N6PBH author log."""

import os
from math import floor, gcd
from textwrap import wrap

import numpy as np

from .. import missing as M
from ..dataset import to_float32
from ..errors import Unsupported
from ..fmt import fmt_any, gnum
from ..interp import command
from ..syntax import parse_standard, split_top
from .fmtconfirm import AUTOMATIC_INTEGER, require_integer_format
from .summ import moments, pctile, wrap_title


@command("describe", 1)
def cmd_describe(it, rest):
    arguments, options = split_top(rest)
    option = (options or "").strip().lower()
    fullnames = bool(option) and "fullnames".startswith(option)
    if arguments.strip() or (options is not None and not fullnames):
        raise Unsupported("describe requires a bare command or the fullnames option")
    ds = it.ds
    ds.require_complete_varlist("describe")
    ds.require_row_order("describe (the Sorted by line)")
    width = it.width()
    if ds.filename and os.path.dirname(os.path.abspath(ds.filename)) != os.path.abspath(it.cwd):
        raise Unsupported("describe of a file outside the working directory")
    if ds.label or ds.notes or any(k.startswith("note") for c in ds.chars.values() for k in c):
        raise Unsupported("describe of a dataset with a label or notes")
    format_width = max(11, 1 + max((len(var.format) for var in ds.vars), default=0))
    label_column = 35 + format_width
    if (not ds.changed and format_width > 11) or label_column + 15 > width:
        raise Unsupported("describe with a display format too wide for the table")

    rule = "-" * width
    it.print("")
    it.print(f"Contains data from {os.path.basename(ds.filename)}" if ds.filename else "Contains data")
    it.print(f" Observations:{ds.N:>14,}")
    it.print(f"    Variables:{len(ds.vars):>14,}{'':18}{ds.timestamp}".rstrip())
    it.print(rule)
    it.print(f"Variable      Storage   {'Display':<{format_width}}Value")
    it.print(f"    name         type    {'format':<{format_width - 1}}label      Variable label")
    it.print(rule)
    for var in ds.vars:
        name = var.name
        if len(name) > 15:
            if fullnames:
                it.print(name)
                name = ""
            else:
                name = name[:13] + "~" + name[-1]
        left = f"{name:<16}{var.type:<8}{var.format:<{format_width}}{var.vlabel:<11}"
        labels = wrap(var.label, width, initial_indent=" " * label_column,
                      subsequent_indent=" " * (label_column + 2))
        if labels and len(var.vlabel) < 10:
            it.print(left + labels[0][label_column:])
            labels = labels[1:]
        else:
            it.print(left.rstrip())
        for line in labels:
            it.print(line)
    it.print(rule)
    it.print(("Sorted by: " + " ".join(ds.sortedby)).rstrip())
    if ds.changed:
        it.print("     Note: Dataset has changed since last saved.")


@command("codebook")
def cmd_codebook(it, rest):
    p = parse_standard(rest)
    width = it.width()
    if not p.varlist or p.if_ or p.in_ or p.weight or p.using or p.opt_text or p.exp is not None:
        raise Unsupported("codebook requires a numeric variable list")
    # 9N6PBH uses width 90; the NOAA cleaning log uses width 200.
    if width not in (90, 200):
        raise Unsupported("codebook at this line width")

    names = it.ds.expand_varlist(p.varlist.split())
    blocks = [_codebook_lines(it.ds, it.ds.find(name), width) for name in names]
    for block in blocks:
        for line in block:
            it.print(line)


def _codebook_units(var, levels):
    if np.all(levels == np.floor(levels)):
        if var.format != "%td":
            require_integer_format(var, levels, "codebook", render_width=9)
        if gcd(*(int(value) for value in levels)) == 1:
            return "1"
    else:
        display = AUTOMATIC_INTEGER.fullmatch(var.format)
        if display and int(display[1]) >= 8 and np.all(np.abs(levels) < 1e5):
            tenths = np.rint(levels * 10)
            restored = tenths / 10
            if var.type == "float":
                restored = to_float32(restored)
            if np.array_equal(levels, restored) and gcd(*(int(value) for value in tenths)) == 1:
                return ".1"
    raise Unsupported(f"codebook units other than 1 or .1 for {var.name}")


def _codebook_lines(ds, var, width):
    if var.isstr or np.any(var.data > M.SYSMISS):
        raise Unsupported(f"codebook storage or missing values for {var.name}")
    values = var.data[var.data < M.SYSMISS]
    levels, counts = np.unique(values, return_counts=True)
    if not len(levels):
        raise Unsupported(f"codebook requires observed data for {var.name}")
    daily_date = var.format == "%td"
    units = _codebook_units(var, levels)
    if len(var.name) + 1 + len(var.label) > width:
        raise Unsupported(f"codebook heading wider than the line for {var.name}")
    categorical = len(levels) <= 9
    labels = ds.value_labels.get(var.vlabel, {})
    if daily_date and categorical:
        raise Unsupported(f"codebook tabulation of daily dates for {var.name}")
    if categorical and (units != "1" or any(value not in labels for value in levels)):
        raise Unsupported(f"codebook requires labels for each category of {var.name}")
    if not categorical and var.vlabel:
        raise Unsupported(f"codebook summary of labeled data for {var.name}")

    missing = ds.N - len(values)
    rule = "-" * width
    spacing = max(width - len(var.label), len(var.name) + 1)
    kind = "Numeric daily date" if daily_date else "Numeric"
    lines = ["", rule, f"{var.name:<{spacing}}{var.label}".rstrip(), rule, "",
             f"{'Type:':>23} {kind} ({var.type})"]
    if categorical:
        lines.append(f"{'Label:':>23} {var.vlabel}")
    range_text = f"[{gnum(levels[0])},{gnum(levels[-1])}]"
    lines.extend(["", f"{'Range:':>23} {range_text:<25}{'Units:':>11} {units}"])
    if daily_date:
        date_range = f"[{fmt_any(levels[0], var.format)},{fmt_any(levels[-1], var.format)}]"
        lines.append(f"{'or equivalently:':>23} {date_range:<25}{'Units:':>11} days")
    lines.extend([
        f"{'Unique values:':>23} {len(levels):<25,}{'Missing .:':>11} {missing:,}/{ds.N:,}",
        "",
    ])
    if categorical:
        lines.append("            Tabulation: Freq.   Numeric  Label")
        for value, count in zip(levels, counts):
            label, *continuations = wrap_title(labels[value], 30)
            lines.append(f"{count:>29,}{gnum(value):>10}  {label}".rstrip())
            lines.extend(" " * 41 + line for line in continuations)
        if missing:
            lines.append(f"{missing:>29,}{'.':>10}")
    else:
        _, mean, variance = moments(values)
        sorted_values = np.sort(values)
        percentiles = [pctile(sorted_values, p) for p in (10, 25, 50, 75, 90)]
        numbers = [gnum(value, 8) for value in percentiles]
        mean_text = f"{gnum(mean, 8):>7}"
        if daily_date:
            mean_day, hours = divmod(floor(mean * 24 + 0.5), 24)
            mean_text += f" = {fmt_any(mean_day, var.format)}"
            if hours:
                mean_text += f" (+ {hours} {'hour' if hours == 1 else 'hours'})"
        lines.extend([
            f"{'Mean:':>23} {mean_text}",
            f"{'Std. dev.:':>23} {gnum(np.sqrt(variance), 8):>7}",
            "",
            "           Percentiles:     10%       25%       50%       75%       90%",
            f"{numbers[0]:>31}" + "".join(f"{number:>10}" for number in numbers[1:]),
        ])
        if daily_date:
            dates = [fmt_any(value, var.format) for value in percentiles]
            lines.append(f"{dates[0]:>31}" + "".join(f"{day:>10}" for day in dates[1:]))
    return lines
