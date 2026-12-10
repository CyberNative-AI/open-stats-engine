"""Generated daily dates checked against the public Stata datetime manuals."""
import io
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine"))

from ose import commands  # noqa: E402,F401
from ose import missing as M  # noqa: E402
from ose.errors import StataError, Unsupported  # noqa: E402
from ose.interp import Interp  # noqa: E402


@pytest.mark.parametrize(("expression", "expected"), [
    ("mdy(12, 31, 1959)", -1),
    ("mdy(1, 1, 1960)", 0),
    ("mdy(1, 1, 100)", -679350),
    ("mdy(12, 31, 9999)", 2936549),
    ("mdy(1, 1, 99)", M.SYSMISS),
    ("mdy(1, 1, 10000)", M.SYSMISS),
    ("mdy(13, 1, 2020)", M.SYSMISS),
    ("mdy(4, 31, 2020)", M.SYSMISS),
    ("mdy(2, 29, 2100)", M.SYSMISS),
    ("mdy(1, 1.5, 1960)", M.SYSMISS),
    ("mdy(1, 1, .b)", M.SYSMISS),
])
def test_mdy_scalar(expression, expected):
    assert Interp().eval_scalar_expr(expression) == expected


def test_mdy_supports_mixed_scalar_and_column_arguments():
    it = Interp()
    it.exec_line("set obs 4")
    it.exec_line("generate yr = 1999 + _n")
    it.exec_line("replace yr = .a in 4")
    it.exec_line("generate elapsed = mdy(2, 29, yr)")
    assert it.ds.find("elapsed").data.tolist() == [14669, M.SYSMISS, M.SYSMISS, M.SYSMISS]
    with pytest.raises(StataError, match="type mismatch"):
        it.exec_line('generate bad = mdy("2", 29, yr)')
    with pytest.raises(Unsupported, match="mdy"):
        it.exec_line("generate bad = mdy(2, 29)")


def test_daily_format_preserves_values_and_adds_calendar_labels():
    out = io.StringIO()
    it = Interp(out=out)
    it.exec_line("set linesize 90")
    it.exec_line("set obs 13")
    it.exec_line("generate elapsed = mdy(1, _n, 1960) in 1/12")
    it.exec_line("format elapsed %td")
    assert it.ds.find("elapsed").data.tolist() == [*range(12), M.SYSMISS]
    it.exec_line("codebook elapsed")
    it.exec_line("list elapsed in 12/13")

    lines = [line.split() for line in out.getvalue().splitlines()]
    assert ["Type:", "Numeric", "daily", "date", "(float)"] in lines
    assert ["Range:", "[0,11]", "Units:", "1"] in lines
    assert ["or", "equivalently:", "[01jan1960,12jan1960]", "Units:", "days"] in lines
    assert ["Unique", "values:", "12", "Missing", ".:", "1/13"] in lines
    assert ["Mean:", "5.5", "=", "06jan1960", "(+", "12", "hours)"] in lines
    assert ["Std.", "dev.:", "3.60555"] in lines
    assert ["1", "2.5", "5.5", "8.5", "10"] in lines
    assert ["02jan1960", "03jan1960", "06jan1960", "09jan1960", "11jan1960"] in lines
    assert ["12.", "|", "12jan1960", "|"] in lines
    assert ["13.", "|", ".", "|"] in lines


def test_daily_date_renderer_refuses_out_of_range_before_printing():
    out = io.StringIO()
    it = Interp(out=out)
    it.exec_line("set obs 12")
    it.exec_line("set linesize 90")
    it.exec_line("generate elapsed = _n")
    it.exec_line("replace elapsed = 3000000 in 12")
    it.exec_line("format elapsed %td")
    before = out.getvalue()
    for command in ("codebook elapsed", "list elapsed in 11/12"):
        with pytest.raises(Unsupported, match="outside the calendar range"):
            it.exec_line(command)
        assert out.getvalue() == before
