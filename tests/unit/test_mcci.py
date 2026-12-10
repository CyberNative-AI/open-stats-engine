"""Exercise mcci through its interpreter entry point on invented tables."""

from io import StringIO
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine"))
from ose import commands  # noqa: E402,F401
from ose.errors import Unsupported  # noqa: E402
from ose.interp import Interp  # noqa: E402


def test_invented_table_preserves_dataset():
    it = Interp(out=StringIO())
    it.exec_line("set obs 2")
    dataset = it.ds
    it.exec_line("mcci 65 4 30 80")
    lines = it.transcript.getvalue().splitlines()
    assert it.ds is dataset and dataset.N == 2
    assert "           Total |        95          84  |        179" in lines
    assert "McNemar's chi2(1) =     19.88    Prob > chi2 = 0.0000" in lines
    assert "Exact McNemar significance probability       = 0.0000" in lines
    assert next(line for line in lines if line.strip().startswith("difference")).split()[1] == "-.1452514"


@pytest.mark.parametrize(("counts", "test"), [
    ("30 1 20 25", "asymptotic"),  # 0.0000 vs 0.0001, both exact variants 0.0000
    ("30 4 26 25", "exact"),       # 0.0001 vs 0.0000, both chi-square tails 0.0001
])
def test_p_value_split_refuses_before_output(counts, test):
    it = Interp(out=StringIO())
    prior = it.r = {"N": 12}
    with pytest.raises(Unsupported, match=rf"{test} p-value rules disagree"):
        it.exec_line(f"mcci {counts}")
    assert it.transcript.getvalue() == ""
    assert it.r is prior


@pytest.mark.parametrize("command", [
    "mcci 65 4 30 80, level(95)", "mcci 65 4 30 80, level(90)", "mcci 65 4 30 80, exact",
    "mcci 65 4 30 80 if 1", "mcci 65 4 30 80 in 1", "mcci 65 4 30 80 [fw=2]",
    "mcci 65 4 30", "mcci 65 4 30 80 2", "mcci 65 4.5 30 80", "mcci 65 -4 30 80",
    "mcci 65 0 30 80", "mcci 65 4 0 80", "mcci 9999999999 4 30 80",
])
def test_unwitnessed_form_refuses(command):
    it = Interp(out=StringIO())
    with pytest.raises(Unsupported):
        it.exec_line(command)
    assert it.transcript.getvalue() == ""


def test_nondefault_confidence_level_refuses():
    it = Interp(out=StringIO())
    it.exec_line("set level 90")
    with pytest.raises(Unsupported, match="default 95% level"):
        it.exec_line("mcci 65 4 30 80")
    assert it.transcript.getvalue() == ""


def test_stored_results_refuse_then_a_returning_command_restores_reads():
    it = Interp(out=StringIO())
    it.exec_line("set obs 2")
    it.exec_line("quietly generate outcome = _n")
    it.exec_line("quietly summarize outcome")
    assert it.result_value("r", "N") == 2
    it.exec_line("quietly mcci 65 4 30 80")
    for statement in ("display r(N)", "local x `r(p_exact)'", "matrix X = r(table)"):
        with pytest.raises(Unsupported, match="mcci stored results"):
            it.exec_line(statement)
    assert it.transcript.getvalue() == ""
    it.exec_line("quietly summarize outcome")
    assert it.result_value("r", "N") == 2
