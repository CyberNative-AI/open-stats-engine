"""Invented controls for the two-sample effect-size command."""

from io import StringIO
from math import sqrt
from pathlib import Path
from statistics import NormalDist
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine"))
from ose import commands  # noqa: E402,F401
from ose.commands.esize import _guarded_hedges, _hedges_rows  # noqa: E402
from ose.dataset import Dataset, Variable  # noqa: E402
from ose.errors import Unsupported  # noqa: E402
from ose.interp import Interp  # noqa: E402
from ose.missing import SYSMISS  # noqa: E402

CALL = "esize twosample y if flag == 0, by(g) all"


def make_interpreter(first=None, second=None):
    first = [0.25, 2.25] * 235 if first is None else first
    second = [0, 2] * 228 if second is None else second
    it = Interp(out=StringIO())
    values = (first + second, [0] * len(first) + [1] * len(second), [0] * (len(first) + len(second)))
    it.ds = Dataset([Variable(name, "double", np.array(data, dtype=float))
                     for name, data in zip(("y", "g", "flag"), values, strict=True)])
    return it


def test_low_df_reference_and_disagreement():
    # Independent fixture for the invented samples [4, 6, 8] and [0, 1, 2, 3, 9].
    d_row = (0.964901281354015, -0.596870809597884, 2.458295700686266)
    exact, approximate = _hedges_rows(6, d_row)
    assert exact == pytest.approx((0.838139004102965, -0.518457914401876, 2.135341252187481), abs=1e-12)
    assert approximate[0] == pytest.approx(0.839044592481752, abs=1e-12)
    with pytest.raises(Unsupported, match="corrections disagree"):
        _guarded_hedges(6, d_row)
    for row in ((0, -0.6, 0), (0, 0, 0.6)):
        with pytest.raises(Unsupported, match="corrections disagree"):
            _guarded_hedges(6, row)


def test_guard_agrees_at_df_378():
    # Equal means from two copies of [-1, 1] * 95. At t=0 the CDF is normal in the noncentrality.
    half_width = NormalDist().inv_cdf(0.975) * sqrt(2 / 190)
    row = (0, -half_width, half_width)
    exact, approximate = _hedges_rows(378, row)
    assert exact != approximate
    assert _guarded_hedges(378, row) == exact
    assert exact[2] == pytest.approx(0.200688769531, abs=1e-12)


@pytest.mark.parametrize("first, second", [([4, 6, 8], [0, 1, 2, 3, 9]), ([-1, 1] * 95, [-1, 1] * 95)])
def test_command_refuses_both_out_of_scope_guard_controls(first, second):
    it = make_interpreter(first, second)
    with pytest.raises(Unsupported, match="residual df"):
        it.exec_line(CALL)
    assert it.transcript.getvalue() == ""


def test_disagreement_at_witnessed_df_emits_nothing():
    shift = 0.10060875749527358
    it = make_interpreter([-1 + shift, 1 + shift] * 235, [-1, 1] * 228)
    old_results = it.r = {"N": 12}
    with pytest.raises(Unsupported, match="Hedges corrections disagree at display precision"):
        it.exec_line(CALL)
    assert it.transcript.getvalue() == ""
    assert it.r is old_results


@pytest.mark.parametrize("stmt", [
    'esizei 10 1 1 10 2 1',
    'esize y if flag == 0, by(g) all',
    'esize twosample y, by(g) all',
    'esize twosample y if flag > 0, by(g) all',
    'esize twosample y if flag == 0 in 1/900, by(g) all',
    'esize twosample y if flag == 0 [aw=1], by(g) all',
    'esize twosample y if flag == 0, by(g flag) all',
    'esize twosample y if flag == 0, by(g)',
    CALL + ' unequal', CALL + ' level(90)', CALL + ' level(90) level(95)', CALL + ' ifin(g)',
])
def test_unwitnessed_syntax_emits_nothing(stmt):
    it = make_interpreter()
    with pytest.raises(Unsupported):
        it.exec_line(stmt)
    assert it.transcript.getvalue() == ""


@pytest.mark.parametrize("name, value, message", [
    ("y", SYSMISS, "missing outcome"), ("g", SYSMISS, "missing outcome"), ("g", 2, "0 and 1"),
])
def test_unwitnessed_data_emits_nothing(name, value, message):
    it = make_interpreter()
    it.ds.var(name).data[0] = value
    with pytest.raises(Unsupported, match=message):
        it.exec_line(CALL)
    assert it.transcript.getvalue() == ""


def test_printed_form_refuses_reads_until_next_returning_command():
    it = make_interpreter()
    it.exec_line("quietly summarize y")
    assert it.result_value("r", "N") == 926
    it.exec_line(CALL + " level(95)")
    assert "[95% conf. interval]" in it.transcript.getvalue()
    for stmt in ('display r(N)', "local x `r(estimate)'", 'matrix X = r(table)'):
        with pytest.raises(Unsupported, match="esize stored results"):
            it.exec_line(stmt)
    it.exec_line("quietly summarize y")
    assert it.result_value("r", "N") == 926
