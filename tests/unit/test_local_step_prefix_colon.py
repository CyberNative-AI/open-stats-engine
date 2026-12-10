import io
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine"))

from ose import commands  # noqa: E402,F401
from ose.errors import Unsupported  # noqa: E402
from ose.interp import Interp  # noqa: E402


def session():
    out = io.StringIO()
    return Interp(out=out), out


def test_local_increment_and_decrement_whole_numbers():
    it, _ = session()
    it.exec_line("local k = 4")
    it.exec_line("local ++k")
    assert it.locals["k"] == "5"
    it.exec_line("local --k")
    it.exec_line("local --k")
    assert it.locals["k"] == "3"
    it.exec_line("local n -1")
    it.exec_line("local ++n")
    assert it.locals["n"] == "0"


def test_local_increment_inside_a_loop(tmp_path):
    do = tmp_path / "steps.do"
    do.write_text('local step = 0\nforeach w in alpha beta gamma {\n    local ++step\n    di "`step\' `w\'"\n}\n')
    it, out = session()
    it.run_file(do)
    assert "1 alpha\n" in out.getvalue() and "3 gamma\n" in out.getvalue()
    assert it.locals["step"] == "3"


@pytest.mark.parametrize("setup", [None, "local k", "local k 2.5", "local k abc"])
def test_local_increment_refuses_without_a_whole_number(setup):
    it, _ = session()
    if setup:
        it.exec_line(setup)
    before = dict(it.locals)
    with pytest.raises(Unsupported):
        it.exec_line("local ++k")
    assert it.locals == before


@pytest.mark.parametrize("line", ["quietly: display 7", "qui: display 7", "capture: display 7"])
def test_prefix_colon_form_runs_the_command_silently(line):
    it, out = session()
    it.exec_line(line)
    assert out.getvalue() == ""


def test_noisily_colon_form_prints():
    it, out = session()
    it.exec_line("noisily: display 7")
    assert out.getvalue().strip() == "7"


def test_quietly_colon_form_changes_data():
    it, _ = session()
    it.exec_line("set obs 3")
    it.exec_line("quietly: generate v = _n * 2")
    assert it.ds.find("v").data.tolist() == [2, 4, 6]
