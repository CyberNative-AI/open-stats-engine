"""replace storage promotion on data of ours.

Census 11-26 (1,771 logs): `was long now double` 33 lines in 32 files, `was long now float` 0; `set type double`
in none of them. A long that receives a non-integer, or an integer beyond long, becomes double: float cannot hold
every long. byte/int receiving a non-integer still become float (`was int now float` 60 lines, 29 files).
"""

import io
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine"))

from ose import commands  # noqa: E402,F401
from ose.dataset import Dataset, Variable  # noqa: E402
from ose.interp import Interp  # noqa: E402


def mk(typ, vals):
    out = io.StringIO()
    it = Interp(out=out)
    it.ds = Dataset([Variable("a", typ, np.asarray(vals, dtype=np.float64))])
    return it, out


def test_long_with_noninteger_becomes_double():
    it, out = mk("long", [3, 8, 120000])
    it.dispatch("replace a = (a + 1)/2")
    assert out.getvalue().splitlines()[0] == "variable a was long now double"
    assert it.ds.var("a").type == "double"
    assert it.ds.var("a").data.tolist() == [2.0, 4.5, 60000.5]


def test_long_with_integers_stays_long():
    it, out = mk("long", [3, 8, 120000])
    it.dispatch("replace a = a * 2")
    assert "now" not in out.getvalue()
    assert it.ds.var("a").type == "long"


def test_int_with_noninteger_still_becomes_float():
    it, out = mk("int", [3, 8, 12])
    it.dispatch("replace a = a / 2")
    assert out.getvalue().splitlines()[0] == "variable a was int now float"


def test_int_with_fraction_and_inexact_whole_number_becomes_double():
    it, out = mk("int", [1, 2])
    it.dispatch("replace a = cond(a == 1, .125, 16777217)")
    assert out.getvalue().splitlines()[0] == "variable a was int now double"
    assert it.ds.var("a").type == "double"
    assert it.ds.var("a").data.tolist() == [0.125, 16777217]


def test_int_with_fraction_and_exact_whole_number_becomes_float():
    it, out = mk("int", [1, 2])
    it.dispatch("replace a = cond(a == 1, .1, 16777218)")
    assert out.getvalue().splitlines()[0] == "variable a was int now float"
    assert it.ds.var("a").type == "float"
    assert it.ds.var("a").data.tolist() == [float(np.float32(0.1)), 16777218]


def test_int_with_fraction_and_value_outside_float_range_becomes_double():
    it, out = mk("int", [3, 8])
    it.dispatch("replace a = cond(a == 3, 1/10, 2e38)")
    assert out.getvalue().splitlines()[0] == "variable a was int now double"
    assert it.ds.var("a").type == "double"
    assert it.ds.var("a").data.tolist() == [0.1, 2e38]


def test_byte_with_inexact_fraction_becomes_float():
    # Witnessed at QQGCLX Main_analysis.log l.1358: a byte indicator replaced by .90 prints `was byte now float`.
    it, out = mk("byte", [1, 2, 3])
    it.dispatch("replace a = .90 if a == 1")
    assert out.getvalue().splitlines()[0] == "variable a was byte now float"
    assert it.ds.var("a").type == "float"
    assert it.ds.var("a").data.tolist() == [float(np.float32(0.9)), 2.0, 3.0]


def test_byte_with_exact_fraction_becomes_float():
    it, out = mk("byte", [1, 2, 3])
    it.dispatch("replace a = a / 2")
    assert out.getvalue().splitlines()[0] == "variable a was byte now float"
    assert it.ds.var("a").data.tolist() == [0.5, 1.0, 1.5]


def test_byte_with_large_integer_stays_double():
    # The control that bounds the rule: a whole number beyond binary32 precision is never stored as float.
    it, out = mk("byte", [1, 2, 3])
    it.dispatch("replace a = 1099511627777 in 1")
    assert out.getvalue().splitlines()[0] == "variable a was byte now double"
    assert it.ds.var("a").data[0] == 1099511627777


def test_byte_with_fraction_and_inexact_whole_number_becomes_double():
    it, out = mk("byte", [1, 2])
    it.dispatch("replace a = cond(a == 1, .9, 1099511627777)")
    assert out.getvalue().splitlines()[0] == "variable a was byte now double"
    assert it.ds.var("a").data.tolist() == [0.9, 1099511627777.0]


def test_byte_with_fraction_outside_float_range_becomes_double():
    it, out = mk("byte", [1, 2])
    it.dispatch("replace a = cond(a == 1, .9, 2e38)")
    assert out.getvalue().splitlines()[0] == "variable a was byte now double"


def test_byte_with_integers_stays_byte():
    it, out = mk("byte", [1, 2, 3])
    it.dispatch("replace a = a + 1")
    assert "now" not in out.getvalue()
    assert it.ds.var("a").type == "byte"
