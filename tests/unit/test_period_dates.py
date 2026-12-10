"""Period dates (monthly, quarterly, weekly, half-yearly, yearly) against an independent calendar.

The reference below uses only Python's `datetime` and plain month counting; it shares no code with
engine/ose/dates.py (which uses integer era arithmetic). Every day and every period from 1900 to 2100 is checked,
plus the edges of the accepted range, missing values and the refusals. Definitions: docs/functions/dates.md.
"""
import io
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine"))

from ose import commands  # noqa: E402,F401
from ose import missing as M  # noqa: E402
from ose.errors import Unsupported  # noqa: E402
from ose.interp import Interp  # noqa: E402

EPOCH = date(1960, 1, 1)
PER_YEAR = {"m": 12, "q": 4, "w": 52, "h": 2}


# --- the independent reference --------------------------------------------------------------------------------

def ref_first_day(unit, year, k):
    """First day (datetime.date) of period k (0-based) of a year."""
    if unit == "w":
        return date(year, 1, 1) + timedelta(days=7 * k)
    return date(year, 1 + k * 12 // PER_YEAR[unit], 1)


def ref_period(unit, day):
    """0-based period of the year that holds a datetime.date."""
    if unit == "w":
        return min((day.timetuple().tm_yday - 1) // 7, 51)
    return (day.month - 1) * PER_YEAR[unit] // 12


def ref_code(unit, year, k):
    return (year - 1960) * PER_YEAR[unit] + k


def days_between(a, b):
    return (b - a).days


ALL_DAYS = [date(1900, 1, 1) + timedelta(days=i) for i in range(days_between(date(1900, 1, 1), date(2100, 12, 31)) + 1)]


def column(it, name, expression, source):
    it.exec_line("clear")
    it.exec_line(f"set obs {len(source)}")
    it.exec_line("generate double v = .")
    it.ds.find("v").data[:] = np.asarray(source, dtype=float)
    it.exec_line(f"generate double {name} = {expression}")
    return it.ds.find(name).data


@pytest.fixture(scope="module")
def it():
    return Interp(out=io.StringIO())


def test_day_parts_match_datetime_on_every_day_1900_2100(it):
    days = [days_between(EPOCH, d) for d in ALL_DAYS]
    want = {
        "year": [d.year for d in ALL_DAYS],
        "yofd": [d.year for d in ALL_DAYS],
        "month": [d.month for d in ALL_DAYS],
        "day": [d.day for d in ALL_DAYS],
        "quarter": [(d.month - 1) // 3 + 1 for d in ALL_DAYS],
        "halfyear": [(d.month - 1) // 6 + 1 for d in ALL_DAYS],
        "doy": [d.timetuple().tm_yday for d in ALL_DAYS],
        "dow": [d.isoweekday() % 7 for d in ALL_DAYS],     # Sunday 0 ... Saturday 6
        "week": [ref_period("w", d) + 1 for d in ALL_DAYS],
    }
    for fn, expected in want.items():
        got = column(it, "r", f"{fn}(v)", days)
        assert got.tolist() == expected, fn


@pytest.mark.parametrize("unit", "mqwh")
def test_period_of_day_matches_datetime_on_every_day_1900_2100(it, unit):
    days = [days_between(EPOCH, d) for d in ALL_DAYS]
    got = column(it, "r", f"{unit}ofd(v)", days)
    assert got.tolist() == [ref_code(unit, d.year, ref_period(unit, d)) for d in ALL_DAYS]


@pytest.mark.parametrize("unit", "mqwh")
def test_period_parts_and_first_day_match_datetime_1900_2100(it, unit):
    n = PER_YEAR[unit]
    years = [y for y in range(1900, 2101) for _ in range(n)]
    ks = [k for _ in range(1900, 2101) for k in range(n)]
    it.exec_line("clear")
    it.exec_line(f"set obs {len(years)}")
    it.exec_line("generate double y = .")
    it.exec_line("generate double p = .")
    it.ds.find("y").data[:] = years
    it.ds.find("p").data[:] = [k + 1 for k in ks]
    it.exec_line(f"generate double code = y{unit}(y, p)")
    it.exec_line(f"generate double first = dof{unit}(code)")
    it.exec_line(f"generate double back = {unit}ofd(first)")
    codes = [ref_code(unit, y, k) for y, k in zip(years, ks)]
    assert it.ds.find("code").data.tolist() == codes
    assert it.ds.find("first").data.tolist() == [days_between(EPOCH, ref_first_day(unit, y, k)) for y, k in zip(years, ks)]
    assert it.ds.find("back").data.tolist() == codes


def test_yearly_conversions_1900_2100(it):
    years = list(range(1900, 2101))
    assert column(it, "r", "dofy(v)", years).tolist() == [days_between(EPOCH, date(y, 1, 1)) for y in years]


@pytest.mark.parametrize(("expression", "expected"), [
    ("ym(1960, 1)", 0), ("ym(1959, 12)", -1), ("yq(1960, 1)", 0), ("yq(1959, 4)", -1),
    ("yw(1960, 1)", 0), ("yw(1959, 52)", -1), ("yh(1960, 1)", 0), ("yh(1959, 2)", -1),
    ("ym(2003, 7)", (2003 - 1960) * 12 + 6), ("ym(2011, 11)", (2011 - 1960) * 12 + 10),
    ("ym(1000, 1)", (1000 - 1960) * 12), ("ym(9999, 12)", (9999 - 1960) * 12 + 11),
    ("dofm(ym(9999, 12))", days_between(EPOCH, date(9999, 12, 1))),
    ("wofd(mdy(12, 31, 2000))", ref_code("w", 2000, 51)),     # week 52 starts on day 358: 23-31 Dec in a leap year
    ("wofd(mdy(12, 23, 2000))", ref_code("w", 2000, 51)),
    ("wofd(mdy(12, 22, 2000))", ref_code("w", 2000, 50)),
    ("wofd(mdy(12, 23, 2001))", ref_code("w", 2001, 50)),     # 24-31 Dec (8 days) in a common year
    ("wofd(mdy(12, 24, 2001))", ref_code("w", 2001, 51)),
    ("dow(mdy(1, 1, 1960))", 5),                              # a Friday
    ("year(mdy(1, 1, 100))", 100), ("month(mdy(12, 31, 9999))", 12),
])
def test_scalar_values(expression, expected):
    assert Interp().eval_scalar_expr(expression) == expected


@pytest.mark.parametrize("expression", [
    "ym(., 1)", "ym(2000, .)", "ym(.a, 1)", "yq(2000, .z)", "dofm(.)", "dofm(.b)", "mofd(.)", "year(.)",
    "month(.c)", "dofy(.)", "wofd(.)", "dofw(.)", "hofd(.)", "dofh(.)", "qofd(.)", "dofq(.)", "dow(.)", "doy(.)",
])
def test_missing_in_missing_out(expression):
    assert Interp().eval_scalar_expr(expression) == M.SYSMISS


def test_missing_rows_stay_missing_and_present_rows_compute():
    it = Interp(out=io.StringIO())
    it.exec_line("set obs 3")
    it.exec_line("generate y = 2000")
    it.exec_line("generate m = _n")
    it.exec_line("replace m = .a in 2")
    it.exec_line("generate d = ym(y, m)")
    assert it.ds.find("d").data.tolist() == [480, M.SYSMISS, 482]


@pytest.mark.parametrize("expression", [
    "ym(2000, 13)", "ym(2000, 0)", "yq(2000, 5)", "yw(2000, 53)", "yh(2000, 3)", "ym(999, 1)", "ym(10000, 1)",
    "ym(2000.5, 1)", "ym(2000, 1.5)", "dofm(1.5)", "mofd(0.5)", "year(0.25)",
    "dofm(ym(9999, 12) + 1)", "dofm(ym(1000, 1) - 1)", "mofd(mdy(12, 31, 999))", "dofy(999)", "year(mdy(1, 1, 100) - 1)",
])
def test_outside_the_documented_domain_refuses(expression):
    with pytest.raises(Unsupported):
        Interp().eval_scalar_expr(expression)


def test_a_refused_row_refuses_the_whole_command():
    it = Interp(out=io.StringIO())
    it.exec_line("set obs 2")
    it.exec_line("generate m = 12 + _n - 1")
    with pytest.raises(Unsupported, match="month outside"):
        it.exec_line("generate d = ym(2000, m)")
    assert not it.ds.has("d")


@pytest.mark.parametrize(("expression", "expected"), [
    ("tm(2012m12)", 635), ("tm(2013,7)", 642), ("tm(2013M7)", 642), ("tm(1960m1)", 0),   # comma form: ILPFS3 l.246
    ("tq(2000q1)", 160), ("tw(2000w52)", 2131), ("th(2000h2)", 81),
    ("ym(2012, 12) == tm(2012m12)", 1), ("tm(2001m3) + 1", 495),
])
def test_literals(expression, expected):
    assert Interp().eval_scalar_expr(expression) == expected


@pytest.mark.parametrize("expression", ["tm(2012q4)", "tm(2012m13)", "tq(2000q5)", "tm(2012-12)", "tm(12)",
                                        "tm(999m1)", "tw(2000w53)"])
def test_literal_outside_its_form_refuses(expression):
    with pytest.raises(Unsupported):
        Interp().eval_scalar_expr(expression)


@pytest.mark.parametrize(("source", "printed"), [
    ("display %tm 494", " 2001m3"),                     # ILPFS3 l.308-314: `di %tm` of r(min) printed " 2001m3"
    ("display %tm 609", "2010m10"),
    ("display %tq 160", "2000q1"),
    ("display %tw 2131", "2000w52"),
    ("display %tw 2080", " 2000w1"),
    ("display %th 81", "2000h2"),
    ("display %ty 2000", "2000"),
    ("display %tm .", "."),
])
def test_display_default_forms(source, printed):
    out = io.StringIO()
    it = Interp(out=out)
    it.exec_line(source)
    assert out.getvalue().splitlines()[0] == printed


@pytest.mark.parametrize("source", ["display %tm 0.5", "display %tm -11521", "display %ty 999",
                                    "display %tmCCYY.NN 531", "display %-tm 537", "display %tc 0"])
def test_display_outside_default_forms_refuses(source):
    with pytest.raises(Unsupported):
        Interp(out=io.StringIO()).exec_line(source)
