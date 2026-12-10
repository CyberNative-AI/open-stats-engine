"""Declare the panel and time keys used by panel and time-series commands."""
import re

import numpy as np

from .. import missing as M
from ..dataset import TimeDeclaration
from ..dates import fmt_date
from ..errors import StataError, Unsupported
from ..interp import command
from ..syntax import opt_lookup, parse_standard
from .fmtconfirm import require_integer_format

# Calendar time variables an open log declares, with the unit word of the `Delta:` line and the frequency option
# that names the same format: %tm (ILPFS3 log 8952346 l.34, tsset with the monthly option), %tq and %td (FJL6VW
# logs 14433764 and 14433989: tsset on a %tq variable, xtset on a %tq and on a %td variable). Weekly, half-yearly
# and yearly variables, a frequency option that would change the format, and delta() on a calendar variable refuse.
CALENDAR = {"%td": ("day", "daily"), "%tm": ("month", "monthly"), "%tq": ("quarter", "quarterly")}
FREQUENCIES = {option: spec for spec, (_, option) in CALENDAR.items()}


def _integer_key(var):
    if var.isstr:
        raise StataError(f"string variable {var.name} not allowed", 109)
    present = var.data[var.data < M.SYSMISS]
    if np.any(present != np.trunc(present)):
        raise StataError(f"{var.name} must contain integer values", 451)
    if np.any(np.abs(present) >= 2**53):
        raise Unsupported("panel or time key outside the exact integer range")


def _groups(declaration):
    """Sorted time keys, grouped by panel, excluding rows without a full key."""
    panel, time, _ = declaration
    if panel is None:
        return [np.sort(time.data[time.data < M.SYSMISS].astype(np.int64))]
    keep = (panel.data < M.SYSMISS) & (time.data < M.SYSMISS)
    ids, times = panel.data[keep], time.data[keep].astype(np.int64)
    order = np.lexsort((times, ids))
    ends = np.flatnonzero(np.diff(ids[order])) + 1
    return np.split(times[order], ends)


def _summary(declaration):
    panel, time, delta = declaration
    lines = []
    if time is None:
        counts = np.unique(panel.data[panel.data < M.SYSMISS], return_counts=True)[1]
        if not len(counts):
            raise StataError("no observations", 2000)
        balance = "balanced" if np.all(counts == counts[0]) else "unbalanced"
    else:
        groups = _groups(declaration)
        if not groups[0].size:
            raise StataError("no observations", 2000)
        gaps = [np.diff(g) for g in groups]
        if any(np.any(d == 0) for d in gaps):
            where = " within panel" if panel is not None else " in sample"
            raise StataError(f"repeated time values{where}", 451)
        if any(np.any(d % delta) for d in gaps):
            raise Unsupported("time values off the delta grid")
        if any(len(g) != len(groups[0]) for g in groups):
            balance = "unbalanced"
        elif all(np.array_equal(g, groups[0]) for g in groups):
            balance = "strongly balanced"
        else:
            balance = "weakly balanced"
    if panel is not None:
        lines.append(f"Panel variable: {panel.name} ({balance})")
    if time is not None:
        first = min(g[0] for g in groups)
        last = max(g[-1] for g in groups)
        # One jump past delta, in any panel, is "a gap"; more are "gaps" (FJL6VW log 14433764 l.10094: 93 quarters
        # over 2000q1-2023q2 print "but with a gap").
        jumps = sum(int(np.count_nonzero(d > delta)) for d in gaps)
        suffix = {0: "", 1: ", but with a gap"}.get(jumps, ", but with gaps")
        calendar = CALENDAR.get(time.format)
        if calendar:
            first, last = (fmt_date(float(v), time.format).strip() for v in (first, last))
            units = calendar[0]
        else:
            units = "unit" if delta == 1 else "units"
        # tsset alone prints the time lines at the margin and `Delta:` after 8 spaces; with a panel line above they
        # move one column right (86 of 86 census text logs, 12-08; FJL6VW SMCL {p 0 15 2}/{col 9} against
        # {p 1 16 2}/{col 10}).
        pad = " " if panel is not None else ""
        lines.append(f"{pad}Time variable: {time.name}, {first} to {last}{suffix}")
        lines.append(f"{pad}        Delta: {delta} {units}")
    return lines


def time_values(ds, var, operator, order):
    """Evaluate one operator in dataset order, before the caller selects rows."""
    declaration = ds.time_declaration
    if declaration is None or declaration.time is None:
        raise StataError("time variable not set", 111)
    if var.isstr:
        raise StataError("type mismatch", 109)
    for key in declaration.keys:
        _integer_key(key)
    panel, time, delta = declaration
    keep = time.data < M.SYSMISS
    if panel is not None:
        keep &= panel.data < M.SYSMISS
    rows = np.flatnonzero(keep)
    ids = panel.data[rows] if panel is not None else np.zeros(len(rows))
    keys = list(zip(ids, map(int, time.data[rows])))
    lookup = dict(zip(keys, rows))
    if len(lookup) != len(keys):
        where = " within panel" if panel is not None else " in sample"
        raise StataError(f"repeated time values{where}", 451)
    shift = delta if operator == "D" else order * delta
    if operator == "F":
        shift = -shift
    partners = np.fromiter(
        (lookup.get((pid, t - shift), -1) for pid, t in keys),
        dtype=np.intp, count=len(keys),
    )
    has_partner = partners >= 0
    dest, source = rows[has_partner], partners[has_partner]
    out = np.full(ds.N, M.SYSMISS)
    if operator != "D":
        out[dest] = var.data[source]
        return out
    if order >= len(keys):
        return out
    values = var.data
    for _ in range(order):
        valid = (values[dest] < M.SYSMISS) & (values[source] < M.SYSMISS)
        if not valid.any():
            return np.full(ds.N, M.SYSMISS)
        out = np.full(ds.N, M.SYSMISS)
        with np.errstate(over="ignore", invalid="ignore"):
            out[dest[valid]] = M.clean(values[dest[valid]] - values[source[valid]])
        values = out
    return out


def _declare(it, rest, xt):
    name = "xtset" if xt else "tsset"
    parsed = parse_standard(rest)
    if any(part is not None for part in (parsed.exp, parsed.if_, parsed.in_, parsed.weight, parsed.using)):
        raise Unsupported(f"{name} qualifiers")
    try:
        opts = opt_lookup(parsed.options, " ".join(["DELta()", *FREQUENCIES]))
    except StataError as exc:
        raise Unsupported(f"{name} {exc.msg}") from exc
    if set(opts) - {"delta", *FREQUENCIES}:
        raise Unsupported(f"{name} options")
    frequencies = [option for option in FREQUENCIES if option in opts]
    words = parsed.varlist.split()
    if not words:
        if opts:
            raise Unsupported(f"{name} options without variables")
        declaration = it.ds.time_declaration
        if declaration is None:
            raise StataError("panel variable not set" if xt else "time variable not set", 111)
    else:
        if len(words) > 2 or any(not re.fullmatch(r"[A-Za-z_]\w*", word, re.ASCII) for word in words):
            raise Unsupported(f"{name} syntax")
        if len(words) == 1 and words[0] == "clear":
            raise Unsupported(f"{name} clear")
        panel = it.ds.find(words[0]) if xt or len(words) == 2 else None
        time = it.ds.find(words[-1]) if not xt or len(words) == 2 else None
        if panel is time:
            raise StataError("panel and time variables must differ", 198)
        if time is not None and time.format.startswith("%t") and time.format not in CALENDAR:
            raise Unsupported(f"{name} calendar time {time.format}")
        if frequencies and (len(frequencies) > 1 or time is None
                            or time.format != FREQUENCIES[frequencies[0]]):
            # The option sets the format; only the case where it is already set is shown in an open log.
            raise Unsupported(f"{name} {frequencies[0]} on a variable not already formatted {FREQUENCIES[frequencies[0]]}")
        if time is not None and time.format in CALENDAR and "delta" in opts:
            raise Unsupported(f"{name} delta() on a calendar time variable")
        val = opts.get("delta", "1")
        if not isinstance(val, str) or not re.fullmatch(r"[+]?[0-9]{1,16}", val.strip()):
            raise Unsupported(f"{name} delta other than a positive integer")
        delta = int(val)
        if not 0 < delta < 2**53 or ("delta" in opts and time is None):
            raise Unsupported(f"{name} delta requires time and a positive exact integer")
        declaration = TimeDeclaration(panel, time, delta)
    if declaration.time is not None and declaration.time.format not in CALENDAR:
        require_integer_format(declaration.time, declaration.time.data, name)
    for key in declaration.keys:
        _integer_key(key)
    lines = _summary(declaration)
    if words:
        it.ds.sort([var.name for var in declaration.keys])
        it.ds.time_declaration = declaration
    it.print()
    for line in lines:
        it.print(line)


@command("xtset", 4)
def cmd_xtset(it, rest):
    _declare(it, rest, xt=True)


@command("tsset", 4)
def cmd_tsset(it, rest):
    _declare(it, rest, xt=False)


def restore_declaration(ds):
    """Restore the panel setting a data file carries in its characteristics (`use` of a file saved after `xtset`).

    The setting lives in `_dta[_TSpanel]`, `_dta[_TStvar]` and `_dta[_TSdelta]` (a hexadecimal float,
    `+1.0000000000000X+000` for 1); `iis` and `tis` repeat the two names. Nothing is printed, as after `use`.
    The panel variable must be in the file and numeric with integer values. The time variable is restored when it
    is in the file; H0TT9U's file names a time variable it no longer holds, and its author log still runs
    `xtreg` on the panel `idd`, so a missing time variable leaves a panel-only setting. A time variable that
    is in the file but string, calendar-formatted or not integer-valued, a delta that is not a positive integer,
    and characteristics that disagree with each other leave the data undeclared, as before. The panel variable is
    read from the file, never guessed from a variable's name."""
    chars = ds.chars.get("_dta", {})
    panel_name = chars.get("_TSpanel") or chars.get("iis")
    if not panel_name or chars.get("iis", panel_name) != panel_name:
        return
    time_name = chars.get("_TStvar") or chars.get("tis") or None
    if chars.get("tis", time_name) != time_name:
        return
    if not ds.has(panel_name):
        return
    panel = ds.var(panel_name)
    time = ds.var(time_name) if time_name and ds.has(time_name) else None
    delta = 1.0
    if time is not None:
        match = re.fullmatch(r"([+-])([01]\.[0-9a-fA-F]+)[xX]([+-][0-9]+)", chars.get("_TSdelta", ""))
        if not match:
            return
        delta = float.fromhex(f"{match.group(1)}0x{match.group(2)}p{int(match.group(3))}")
        if not (delta == int(delta) and 0 < delta < 2**53):
            return
    keys = [var for var in (panel, time) if var is not None]
    if panel is time or any(var.isstr for var in keys) or (time is not None and time.format.startswith("%t")):
        return
    try:
        for key in keys:
            _integer_key(key)
    except (StataError, Unsupported):
        return
    ds.time_declaration = TimeDeclaration(panel, time, int(delta))
