"""Invented data for describe's fixed grid and rules at the printed width."""

import io
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "engine"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "harness"))

from ose import commands  # noqa: E402,F401
from ose.__main__ import main  # noqa: E402
from ose.dataset import Dataset, Variable  # noqa: E402
from ose.dta import write_dta  # noqa: E402
from ose.errors import Unsupported  # noqa: E402
from ose.interp import Interp  # noqa: E402
from run import log_linesize  # noqa: E402

LONG = "Invented share of orchard plots under shared irrigation, all rounds"


def _write_dataset(tmp_path, monkeypatch):
    vars_ = [Variable("plot_year", "int", np.array([1., 2., 3.]), "%9.0g", "Year of the round"),
             Variable("orchard_share", "float", np.array([.1, .2, .3], dtype=np.float32).astype(float), "%9.0g", LONG),
             Variable("region_code", "str4", np.array(["ab", "cd", "ef"], dtype=object))]
    ds = Dataset(vars_)
    ds.sortedby = ["plot_year"]
    with monkeypatch.context() as patch:
        patch.setattr("ose.dta.time.strftime", lambda fmt: "03 Mar 2021 09:10")
        write_dta(ds, tmp_path / "invented.dta")


def _session(tmp_path, monkeypatch):
    _write_dataset(tmp_path, monkeypatch)
    out = io.StringIO()
    it = Interp(cwd=str(tmp_path), out=out)
    it.dispatch("use invented.dta, clear")
    return it, out


def _block(out, cmd):
    return out.getvalue().split(f". {cmd}\n", 1)[1].split("\n. ", 1)[0]


def test_wide_describe_rules_rows_and_spellings(tmp_path, monkeypatch):
    it, out = _session(tmp_path, monkeypatch)
    do = tmp_path / "invented.do"
    do.write_text("set linesize 169\nd\nde\ndescribe\n")
    it.run_file(str(do))
    d, de = _block(out, "d"), _block(out, "de")
    full = _block(out, "describe")
    assert d == de == full
    rules = [line for line in full.split("\n") if line and set(line) == {"-"}]
    assert [len(r) for r in rules] == [169, 169, 169]
    assert "plot_year       int     %9.0g                 Year of the round\n" in full
    assert "orchard_share   float   %9.0g                 " + LONG + "\n" in full
    assert "\nregion_code     str4    %" in full  # default string format is not the subject here
    assert "Sorted by: plot_year" in full
    assert " Observations:             3\n" in full
    assert "    Variables:             3                  03 Mar 2021 09:10\n" in full
    headings = next(line for line in full.splitlines() if "Variable label" in line)
    assert [headings.index(word) for word in ("type", "label", "Variable label")] == [17, 35, 46]


@pytest.mark.parametrize("command", ["d, short", "d plot*", "de orchard_share"])
def test_wide_describe_unwitnessed_forms_refuse(tmp_path, monkeypatch, command):
    it, out = _session(tmp_path, monkeypatch)
    it.dispatch("set linesize 169")
    before = out.getvalue()
    with pytest.raises(Unsupported):
        it.dispatch(command)
    assert out.getvalue() == before


def test_describe_rule_after_set_linesize(tmp_path, monkeypatch):
    it, out = _session(tmp_path, monkeypatch)
    it.dispatch("set linesize 120")
    it.dispatch("de")
    assert out.getvalue().splitlines().count("-" * 120) == 3


def test_describe_rule_from_log_header(tmp_path, monkeypatch):
    _write_dataset(tmp_path, monkeypatch)
    header_rule = "-" * 169
    source = tmp_path / "invented.do"
    transcript = tmp_path / "transcript.txt"
    source.write_text("use invented.dta, clear\nde\n")
    linesize = log_linesize(f"{header_rule}\n      name: sample\n")
    assert main(["run", str(source), "--cwd", str(tmp_path), "--transcript", str(transcript),
                 "--linesize", str(linesize)]) == 0
    rules = [line for line in transcript.read_text().splitlines() if set(line) == {"-"}]
    assert rules == [header_rule] * 3
