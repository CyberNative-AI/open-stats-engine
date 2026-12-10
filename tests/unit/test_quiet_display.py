import io
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine"))

from ose import commands  # noqa: E402,F401
from ose.errors import StataError, Unsupported  # noqa: E402
from ose.interp import Interp  # noqa: E402


@pytest.fixture
def session():
    out = io.StringIO()
    it = Interp(out=out)
    it.exec_line("set obs 4")
    it.exec_line("generate group = _n")
    it.exec_line("generate value = -_n")
    return it, out


@pytest.mark.parametrize("command", [
    "quietly list",
    "quietly list g value if group > 1 in 2/l, noobs separator(0)",
    "capture list group-value, clean nolabel noheader",
    "quietly table group if value < 0, c(sum value) row",
    "quietly table group value if group < 2 in 1/3, contents(freq mean value sd value min value max value count value n value) row col",
])
def test_quiet_displays_emit_nothing_and_preserve_results(session, command):
    it, out = session
    it.r, it.e = r, e = {"N": 4}, {"N": 3}
    out.truncate(0)
    out.seek(0)
    it.exec_line(command)
    assert out.getvalue() == ""
    assert it.r is r and it.e is e
    assert r == {"N": 4} and e == {"N": 3}
    assert it.ds.find("value").data.tolist() == [-1, -2, -3, -4]


@pytest.mark.parametrize("command, rc", [
    ("quietly list absent", 111),
    ("quietly list group if absent > 0", 111),
    ("quietly list group if", 198),
    ("quietly list group in 2/bad", 198),
    ("quietly list group in 7", 198),
    ("quietly table absent, c(freq)", 111),
    ("quietly table group if absent > 0, c(freq)", 111),
    ("quietly table group, c(sum absent)", 111),
])
def test_quiet_displays_keep_runtime_errors(session, command, rc):
    it, _ = session
    with pytest.raises(StataError) as error:
        it.exec_line(command)
    assert error.value.rc == rc


def test_capture_records_quiet_display_error(session):
    it, _ = session
    it.exec_line("capture list absent")
    assert it.rc == 111
    assert it.quiet == 0


def test_list_numeric_range_renders_observation_numbers_and_divider(session):
    it, out = session
    it.exec_line("set obs 12")
    it.exec_line("replace group = _n")
    it.exec_line("replace value = -2 * _n in 1/10")
    out.seek(0)
    out.truncate()
    it.exec_line("list group value in 6/11")
    assert out.getvalue() == (
        "\n"
        "     +---------------+\n"
        "     | group   value |\n"
        "     |---------------|\n"
        "  6. |     6     -12 |\n"
        "  7. |     7     -14 |\n"
        "  8. |     8     -16 |\n"
        "  9. |     9     -18 |\n"
        " 10. |    10     -20 |\n"
        "     |---------------|\n"
        " 11. |    11       . |\n"
        "     +---------------+\n"
    )


@pytest.mark.parametrize("command", [
    "table group, contents(freq)",
    "list group in 1/2, clean",
    "quietly list group, unsupported", "quietly list group, separator(abc)",
    "quietly list group, separator(abc) separator(0)",
    "quietly table group, c(median value)", "capture table absent, c(median value)",
    "quietly table group, c(sum)", "quietly table group, c(freq value)",
    "quietly table group, c()", "quietly table group, c(freq) row(1)",
    "quietly table group, c(freq) contents(freq)",
    "quietly table group, c(sum absent) c(freq)",
])
def test_unimplemented_displays_refuse(session, command):
    it, _ = session
    with pytest.raises(Unsupported):
        it.exec_line(command)
