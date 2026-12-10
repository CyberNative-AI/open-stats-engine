"""tsset/xtset on a calendar time variable: header lines, frequency options, refusals and time operators."""
import io
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine"))
from ose import commands  # noqa: E402,F401
from ose.errors import Unsupported  # noqa: E402
from ose.interp import Interp  # noqa: E402
from ose.missing import SYSMISS  # noqa: E402


def session(*lines):
    it = Interp(out=io.StringIO())
    for line in lines:
        it.exec_line(line)
    return it


def command(it, source):
    it.transcript.seek(0)
    it.transcript.truncate()
    it.exec_line(source)
    return it.transcript.getvalue()


def monthly(n=6, drop=None):
    lines = [f"set obs {n}", "generate mon = ym(2001, 3) + _n - 1", "format mon %tm", "generate x = _n * _n"]
    if drop:
        lines.append(f"drop in {drop}")
    return session(*lines)


def test_monthly_header_and_option():
    it = monthly()
    out = command(it, "tsset mon, monthly")
    assert out == "\nTime variable: mon, 2001m3 to 2001m8\n        Delta: 1 month\n"
    assert command(it, "tsset mon") == out
    assert command(it, "tsset") == out


def test_quarterly_panel_header_with_gaps():
    it = session("set obs 6", "generate id = 1 + (_n > 3)", "generate t = yq(2000, 1) + mod(_n - 1, 3) * 2",
                 "format t %tq")
    out = command(it, "xtset id t")
    assert out == ("\nPanel variable: id (strongly balanced)\n"
                   " Time variable: t, 2000q1 to 2001q1, but with gaps\n"
                   "         Delta: 1 quarter\n")


def test_daily_header():
    it = session("set obs 3", "generate d = mdy(3, 1, 2000) + _n", "format d %td")
    assert command(it, "tsset d, daily") == "\nTime variable: d, 02mar2000 to 04mar2000\n        Delta: 1 day\n"


@pytest.mark.parametrize(("drop", "suffix"), [(None, ""), ("3", ", but with a gap"), ("3/4", ", but with a gap"),
                                               ("2 ", None)])
def test_gap_wording_counts_jumps(drop, suffix):
    it = monthly(drop=drop)
    if suffix is None:                      # two separate jumps
        it.exec_line("drop in 4")
        suffix = ", but with gaps"
    out = command(it, "tsset mon")
    assert out.splitlines()[1].endswith("2001m8" + suffix)


def test_lags_leads_and_differences_follow_calendar_periods():
    it = monthly(drop="3")
    command(it, "tsset mon")
    it.exec_line("generate lx = L.x")
    it.exec_line("generate fx = F.x")
    it.exec_line("generate dx = D.x")
    it.exec_line("generate l2x = L2.x")
    # rows: 2001m3 x=1, m4 4, (m5 dropped), m6 16, m7 25, m8 36
    assert it.ds.find("lx").data.tolist() == [SYSMISS, 1, SYSMISS, 16, 25]
    assert it.ds.find("fx").data.tolist() == [4, SYSMISS, 25, 36, SYSMISS]
    assert it.ds.find("dx").data.tolist() == [SYSMISS, 3, SYSMISS, 9, 11]
    assert it.ds.find("l2x").data.tolist() == [SYSMISS, SYSMISS, 4, SYSMISS, 16]


@pytest.mark.parametrize("source", [
    "tsset mon, quarterly",          # the option would change the format: not witnessed
    "tsset mon, monthly quarterly",
    "tsset mon, delta(2)",
    "tsset mon, weekly",
    "tsset mon, format(%tmCCYY)",
    "tsset x, monthly",             # a %9.0g variable the option would reformat
])
def test_unwitnessed_combinations_refuse(source):
    it = monthly()
    with pytest.raises(Unsupported):
        it.exec_line(source)
    assert it.ds.time_declaration is None


@pytest.mark.parametrize("fmt", ["%tw", "%th", "%ty", "%tc", "%tmCCYY.NN"])
def test_other_calendar_formats_refuse(fmt):
    it = session("set obs 3", "generate t = 2000 + _n")
    it.ds.find("t").format = fmt
    with pytest.raises(Unsupported):
        it.exec_line("tsset t")


def test_delta_on_a_calendar_variable_refuses_even_on_its_grid():
    it = session("set obs 3", "generate mon = ym(2001, 1) + 2 * _n", "format mon %tm")
    with pytest.raises(Unsupported, match="delta"):
        it.exec_line("tsset mon, delta(2)")
    assert it.ds.time_declaration is None
