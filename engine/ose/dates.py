"""Stata's proleptic Gregorian calendar: daily dates and the period dates built on them.

A daily date counts days from 01jan1960. A period date counts periods from the first period of 1960:
monthly 1960m1 = 0, quarterly 1960q1 = 0, weekly 1960w1 = 0, half-yearly 1960h1 = 0. A yearly date is the year.
Weeks: week 1 of a year starts on 1 January and each week has 7 days, except week 52, which runs to 31 December
(8 or 9 days). Algorithm, sources and the cross-check are in docs/functions/dates.md.
"""
import re
from datetime import date, timedelta
from math import floor

import numpy as np

from . import missing as M
from .errors import Unsupported


EPOCH = date(1960, 1, 1)
FIRST_DAY = (date(100, 1, 1) - EPOCH).days
LAST_DAY = (date.max - EPOCH).days
MONTHS = ("jan", "feb", "mar", "apr", "may", "jun",
          "jul", "aug", "sep", "oct", "nov", "dec")

# Periods per year for each period unit, and the letter its display and literal use.
PER_YEAR = {"m": 12, "q": 4, "w": 52, "h": 2}
# The year argument of ym()/yq()/yw()/yh() and the years every period conversion and display accepts.
# Inside this range all four-digit forms are unambiguous; outside it the engine refuses instead of guessing.
YEAR_MIN, YEAR_MAX = 1000, 9999
# Display widths of the default period formats: the longest four-digit-year text (2001m10, 2001q1, 2001w52,
# 2001h1, 2001). A value is right-aligned in that width (ILPFS3 log 8952346 l.308-314: `di %tm` of 2001m3 gives
# " 2001m3").
WIDTH = {"%td": 9, "%tm": 7, "%tq": 6, "%tw": 7, "%th": 6, "%ty": 4}


def day_from_parts(month, day, year):
    # https://www.stata.com/manuals/fndateandtimefunctions.pdf
    if not (1 <= month <= 12 and 1 <= day <= 31 and 100 <= year <= 9999):
        return M.SYSMISS
    if any(value != int(value) for value in (month, day, year)):
        return M.SYSMISS
    try:
        return (date(int(year), int(month), int(day)) - EPOCH).days
    except ValueError:
        return M.SYSMISS


# --- integer civil calendar (vectorised) ---------------------------------------------------------------------
# Days from 0000-03-01 in the proleptic Gregorian calendar, in 400-year eras of 146,097 days (H. Hinnant,
# "chrono-Compatible Low-Level Date Algorithms", https://howardhinnant.github.io/date_algorithms.html).
_SHIFT = 719468 - 3653          # 1970-01-01 is day 719468 from 0000-03-01; 1960-01-01 is 3653 days earlier


def civil(days):
    """(year, month, day) int64 arrays for integer day counts from 01jan1960."""
    z = np.asarray(days, dtype=np.int64) + _SHIFT
    era = np.floor_divide(z, 146097)
    doe = z - era * 146097
    yoe = (doe - doe // 1460 + doe // 36524 - doe // 146096) // 365
    doy = doe - (365 * yoe + yoe // 4 - yoe // 100)
    mp = (5 * doy + 2) // 153
    d = doy - (153 * mp + 2) // 5 + 1
    m = np.where(mp < 10, mp + 3, mp - 9)
    y = yoe + era * 400 + (m <= 2)
    return y, m, d


def days_from_civil(y, m, d):
    """Integer day counts from 01jan1960 for valid (year, month, day) int64 arrays."""
    y = np.asarray(y, dtype=np.int64) - (np.asarray(m) <= 2)
    m = np.asarray(m, dtype=np.int64)
    era = np.floor_divide(y, 400)
    yoe = y - era * 400
    doy = (153 * np.where(m > 2, m - 3, m + 9) + 2) // 5 + np.asarray(d, dtype=np.int64) - 1
    doe = yoe * 365 + yoe // 4 - yoe // 100 + doy
    return era * 146097 + doe - _SHIFT


def _day_of_year(days, y):
    return days - days_from_civil(y, 1, 1) + 1


# --- expression functions ----------------------------------------------------------------------------------

def _apply(name, f, args, checks):
    """Missing in, missing out. A present argument must be an integer inside its domain, or the call refuses."""
    scalar = all(not isinstance(a, np.ndarray) for a in args)
    arrays = [np.asarray(a, dtype=np.float64) for a in args]
    shape = np.broadcast(*arrays).shape
    arrays = [np.broadcast_to(a, shape) for a in arrays]
    present = np.ones(shape, dtype=bool)
    for a in arrays:
        present &= a < M.SYSMISS
    out = np.full(shape, M.SYSMISS)
    if present.any():
        vals = [a[present] for a in arrays]
        for v, (lo, hi, what) in zip(vals, checks):
            if np.any(v != np.trunc(v)):
                raise Unsupported(f"{name}() with a non-integer {what}")
            if np.any((v < lo) | (v > hi)):
                raise Unsupported(f"{name}() with {what} outside {lo} to {hi}")
        out[present] = f(*(v.astype(np.int64) for v in vals))
    return float(out) if scalar else out


def _period_bounds(unit):
    n = PER_YEAR[unit]
    return (YEAR_MIN - 1960) * n, (YEAR_MAX - 1960) * n + n - 1


DAY_BOUNDS = (int(days_from_civil(YEAR_MIN, 1, 1)), int(days_from_civil(YEAR_MAX, 12, 31)))


def period_from_parts(unit):
    """ym(), yq(), yw(), yh(): (year - 1960) * periods per year + period - 1."""
    n = PER_YEAR[unit]
    checks = [(YEAR_MIN, YEAR_MAX, "year"), (1, n, {"m": "month", "q": "quarter", "w": "week", "h": "half"}[unit])]
    return lambda name, y, p: _apply(name, lambda y, p: (y - 1960) * n + p - 1, (y, p), checks)


def _first_day(unit, period):
    n = PER_YEAR[unit]
    y = 1960 + np.floor_divide(period, n)
    k = period - (y - 1960) * n                      # 0-based period within its year
    if unit == "w":
        return days_from_civil(y, 1, 1) + 7 * k
    return days_from_civil(y, 1 + k * (12 // n), 1)


def _period_of_day(unit, days):
    y, m, _ = civil(days)
    n = PER_YEAR[unit]
    if unit == "w":
        k = np.minimum((_day_of_year(days, y) - 1) // 7, 51)
    else:
        k = (m - 1) // (12 // n)
    return (y - 1960) * n + k


def day_of_period(unit):
    """dofm(), dofq(), dofw(), dofh(): the first day of the period."""
    lo, hi = _period_bounds(unit)
    return lambda name, p: _apply(name, lambda p: _first_day(unit, p), (p,), [(lo, hi, "date")])


def period_of_day(unit):
    """mofd(), qofd(), wofd(), hofd(): the period that contains the day."""
    lo, hi = DAY_BOUNDS
    return lambda name, d: _apply(name, lambda d: _period_of_day(unit, d), (d,), [(lo, hi, "date")])


def dofy(name, y):
    return _apply(name, lambda y: days_from_civil(y, 1, 1), (y,), [(YEAR_MIN, YEAR_MAX, "year")])


def _part(f):
    lo, hi = FIRST_DAY, LAST_DAY                      # the days mdy() makes and %td displays
    return lambda name, d: _apply(name, f, (d,), [(lo, hi, "date")])


def _dow(d):
    return np.mod(d + 5, 7)                           # 01jan1960 was a Friday; Sunday is 0


DAY_PARTS = {
    "year": _part(lambda d: civil(d)[0]),
    "yofd": _part(lambda d: civil(d)[0]),
    "month": _part(lambda d: civil(d)[1]),
    "day": _part(lambda d: civil(d)[2]),
    "quarter": _part(lambda d: (civil(d)[1] - 1) // 3 + 1),
    "halfyear": _part(lambda d: (civil(d)[1] - 1) // 6 + 1),
    "week": _part(lambda d: np.minimum((_day_of_year(d, civil(d)[0]) - 1) // 7, 51) + 1),
    "dow": _part(_dow),
    "doy": _part(lambda d: _day_of_year(d, civil(d)[0])),
}


# --- literals: tm(2012m12), tm(2013,7), tq(2000q1), tw(2000w1), th(2000h1) ----------------------------------
_LITERAL = re.compile(r"(\d{4})(?:([mqwh])|,)(\d{1,2})", re.I)


def period_literal(unit, text):
    """The period date of a tm()/tq()/tw()/th() literal. The year and period are separated by the unit letter or a
    comma (ILPFS3 log 8952346 l.246); any other text refuses."""
    m = _LITERAL.fullmatch(text.strip())
    if not m or (m[2] and m[2].lower() != unit):
        raise Unsupported(f"t{unit}({text}) literal")
    y, p = int(m[1]), int(m[3])
    if not (YEAR_MIN <= y <= YEAR_MAX and 1 <= p <= PER_YEAR[unit]):
        raise Unsupported(f"t{unit}({text}) literal outside the calendar")
    return float((y - 1960) * PER_YEAR[unit] + p - 1)


# --- display -------------------------------------------------------------------------------------------------

def period_text(unit, value):
    """2001m3, 2000q1, 2000w52, 2000h2, or the year for %ty."""
    if unit == "y":
        if not YEAR_MIN <= value <= YEAR_MAX:
            raise Unsupported("yearly date display outside 1000 to 9999")
        return str(int(value))
    lo, hi = _period_bounds(unit)
    if not lo <= value <= hi:
        raise Unsupported(f"%t{unit} display outside 1000 to 9999")
    n = PER_YEAR[unit]
    v = int(value)
    y, k = 1960 + v // n, v % n
    return f"{y}{unit}{k + 1}"


def fmt_date(value, spec):
    # https://www.stata.com/manuals/ddatetimedisplayformats.pdf
    if spec not in WIDTH:
        raise Unsupported(f"date display format {spec}")
    if value >= M.SYSMISS:
        return M.missing_label(value)
    if spec != "%td":
        if value != int(value):
            raise Unsupported(f"{spec} display of a non-integer value")
        return period_text(spec[2], value).rjust(WIDTH[spec])
    if not FIRST_DAY <= value <= LAST_DAY:
        raise Unsupported("daily date display outside the calendar range")
    # A fractional summary statistic belongs to the day that contains it.
    day = EPOCH + timedelta(days=floor(value))
    return f"{day.day:02d}{MONTHS[day.month - 1]}{day.year:04d}"
