"""Package installs as silent no-ops, and bare `log` (docs/decisions.md section 8, as amended)."""

import io
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine"))

from ose.errors import Unsupported  # noqa: E402
from ose.interp import Interp  # noqa: E402
from ose import commands  # noqa: E402,F401  (registers the commands, so the file passes when run alone)


def session(tmp_path):
    out = io.StringIO()
    return Interp(cwd=str(tmp_path), out=out), out


@pytest.mark.parametrize("line", ["capture ssc install tablepkg", "cap ssc install estout, replace",
                                  "capture net install plotpkg, from(somewhere)",
                                  "quietly capture ssc install ftools"])
def test_captured_install_is_a_silent_no_op_with_rc_zero(tmp_path, line):
    it, out = session(tmp_path)
    it.rc = 7
    it.dispatch(line)
    assert it.rc == 0
    assert out.getvalue() == ""


@pytest.mark.parametrize("line", ["ssc install tablepkg", "net install plotpkg.pkg", "ssc install tablepkg, replace",
                                  "net install plotpkg, from(somewhere) replace",
                                  "quietly ssc install tablepkg", "capture noisily ssc install tablepkg",
                                  "noisily net install plotpkg, from(somewhere)"])
def test_shown_install_is_a_silent_no_op(tmp_path, line):
    # What an install prints is the state of the authors' ado folder (already up to date, or installed), not a result.
    it, out = session(tmp_path)
    it.dispatch(line)
    assert out.getvalue() == ""


def test_shown_install_under_capture_noisily_leaves_rc_zero(tmp_path):
    it, out = session(tmp_path)
    it.rc = 7
    it.dispatch("capture noisily ssc install tablepkg, replace")
    assert it.rc == 0
    assert out.getvalue() == ""


@pytest.mark.parametrize("line", ["capture ssc describe tablepkg", "capture net from somewhere", "capture ssc",
                                  "ssc describe tablepkg", "net get plotpkg", "ssc hot", "net"])
def test_other_package_commands_stay_unsupported(tmp_path, line):
    it, _ = session(tmp_path)
    with pytest.raises(Unsupported):
        it.dispatch(line)


def test_command_from_an_unimplemented_package_still_stops(tmp_path):
    it, _ = session(tmp_path)
    it.dispatch("capture ssc install tablepkg")
    with pytest.raises(Exception):
        it.dispatch("tablepkg using results.doc")


@pytest.mark.parametrize("line", ["log", "quietly log", "log query"])
def test_bare_log_is_log_query(tmp_path, line):
    it, out = session(tmp_path)
    it.dispatch(line)
    assert out.getvalue() == ""


def run_do(tmp_path, text):
    do = tmp_path / "main.do"
    do.write_text(text)
    out = io.StringIO()
    it = Interp(cwd=str(tmp_path), out=out)
    it.run_file(str(do))
    return it, out.getvalue()


def test_shown_install_before_the_do_files_own_log_is_a_no_op(tmp_path):
    it, out = run_do(tmp_path, "clear\nssc install tablepkg, replace\nnet install plotpkg, from(x)\n"
                               "capture log close\ncapture log using \"main.log\", replace\ndisplay 1\nlog close\n")
    assert it.rc == 0
    assert (tmp_path / "main.log").read_text().count("display 1") == 1
    assert "ssc install" not in (tmp_path / "main.log").read_text()


@pytest.mark.parametrize("text", [
    "clear\nssc install tablepkg\ndisplay 1+1\n",                                # no log of its own
    "log using \"a.log\", replace\nssc install tablepkg\ndisplay 1+1\nlog close\n",   # a log is open
    "log using \"a.log\", replace\nlog close\nssc install tablepkg\ndisplay 1+1\n",   # its log came before
])
def test_shown_install_runs_on_to_the_next_command(tmp_path, text):
    it, out = run_do(tmp_path, text)
    assert it.rc == 0
    assert "\n2\n" in out
    assert "ose:" not in out


def test_shown_install_in_an_open_log_prints_its_echo_and_nothing_else(tmp_path):
    run_do(tmp_path, "log using \"a.log\", replace text\nssc install tablepkg, replace\ndisplay 3\nlog close\n")
    lines = (tmp_path / "a.log").read_text().splitlines()
    i = next(k for k, l in enumerate(lines) if l.startswith(". ssc install"))
    assert lines[i + 1].startswith(". display 3")


def test_unimplemented_package_after_a_shown_install_stops_where_it_is_used(tmp_path):
    with pytest.raises(Unsupported):
        run_do(tmp_path, "ssc install tablepkg, replace\ndisplay 1\ntablepkg using results.doc\n")


def test_set_rmsg_on_and_off_are_silent(tmp_path):
    # Rules .29: the timing line is clock output, set aside on both sides; the engine prints none.
    it, out = session(tmp_path)
    it.dispatch("set rmsg off")
    it.dispatch("set rmsg on")
    it.dispatch("display 1+1")
    assert out.getvalue() == "2\n"
    assert it.settings["rmsg"] == "on"
