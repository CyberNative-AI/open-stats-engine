import io
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine"))

import ose.commands  # noqa: E402,F401
from ose.errors import Unsupported  # noqa: E402
from ose.interp import Interp  # noqa: E402


@pytest.fixture
def session(tmp_path):
    out = io.StringIO()
    it = Interp(cwd=str(tmp_path), out=out)
    for line in (
        "set obs 5",
        "generate byte group = 2 - mod(_n, 2) in 1/4",
        "generate float reading = 52.13428497314453 in 1",
        "replace reading = 52.1342887878418 in 3",
        "replace reading = 41 in 2",
        "replace reading = .a in 4",
        "replace reading = 90 in 5",
        "generate int count = 30 if _n == 1 | _n == 2",
        "replace count = 21 in 4",
    ):
        it.exec_line(line)
    out.seek(0)
    out.truncate()
    return it, out


def test_visible_contents_use_independent_denominators_and_float_cells(session):
    it, out = session
    it.exec_line("table group, c(mean count mean reading)")
    assert out.getvalue().splitlines() == [
        "",
        "----------------------------------------",
        "    group |   mean(count)  mean(reading)",
        "----------+-----------------------------",
        "        1 |            30       52.13428",
        "        2 |          25.5             41",
        "----------------------------------------",
    ]


def test_visible_contents_full_option_single_column(session):
    it, out = session
    it.exec_line("table group if group == 2, contents(mean reading)")
    assert out.getvalue().splitlines() == [
        "",
        "-------------------------",
        "    group | mean(reading)",
        "----------+--------------",
        "        2 |            41",
        "-------------------------",
    ]


@pytest.mark.parametrize(("args", "reason"), [
    ("group, c(sum reading)", "statistic sum"),
    ("group, c(mean)", "requires a variable name"),
    ("group, c()", "requires one or more"),
    ("group, c(mean reading) c(mean count)", "repeated table options"),
    ("group, c(mean reading) contents(mean count)", "cannot combine"),
    ("group, c(mean reading) by(count)", "options: by"),
    ("group, c(mean reading) row", "options: row"),
    ("group, c(mean reading) col", "options: col"),
    ("group, c(mean reading) cw", "options: cw"),
    ("group, c(mean reading) missing", "options: missing"),
    ("group, c(mean reading) format(%9.0g)", "options: format"),
    ("group count, c(mean reading)", "requires one row variable"),
    ("group [fw=count], c(mean reading)", "weights"),
])
def test_visible_contents_refuse_unsupported_syntax_before_output(session, args, reason):
    it, out = session
    with pytest.raises(Unsupported, match=reason):
        it.exec_line(f"table {args}")
    assert not out.getvalue()


@pytest.mark.parametrize(("setup", "args", "reason"), [
    ('generate str1 text = "x"', "group, c(mean text)", "string variable text"),
    ('generate str1 text = "x"', "text, c(mean reading)", "string or value-labelled row"),
    ("generate double wide = 40", "group, c(mean wide)", "double source wide"),
    ("generate float wide = 100 if group == 2", "group, c(mean reading mean wide)", "outside"),
    ("generate float wide = -1 if group == 2", "group, c(mean reading mean wide)", "outside"),
    ("label values group grouplabel", "group, c(mean reading)", "value-labelled row"),
])
def test_visible_contents_refuse_unwitnessed_data_before_output(session, setup, args, reason):
    it, out = session
    if setup.startswith("label"):
        it.exec_line('label define grouplabel 1 "One"')
    it.exec_line(f"quietly {setup}")
    assert not out.getvalue()
    with pytest.raises(Unsupported, match=reason):
        it.exec_line(f"table {args}")
    assert not out.getvalue()


def test_visible_contents_field_is_the_longest_header_shared_by_all_columns(session):
    it, out = session
    it.exec_line("quietly generate float wt = reading")
    it.exec_line("table group, c(mean wt mean reading)")
    lines = out.getvalue().splitlines()
    assert lines[2] == "    group |      mean(wt)  mean(reading)"
    assert lines[4] == "        1 |      52.13428       52.13428"


@pytest.mark.parametrize(("setup", "args", "reason"), [
    # Header "mean(r)" is 7 wide: the two width rules give 10 and 9.
    ("generate float r = reading", "group, c(mean r)", "width rule not witnessed"),
    ("generate float averylongname = reading", "group, c(mean averylongname)", "evidenced widths"),
    # Eight 5s and one 10: double mean 5.555556, float-rounded 5.555555.
    ("generate int five = cond(_n == 1, 10, 5)", "one, c(mean five)", "needs float rounding"),
])
def test_visible_contents_refuse_where_rules_disagree(session, setup, args, reason):
    it, out = session
    it.exec_line("quietly set obs 9")
    it.exec_line("quietly generate byte one = 1")
    it.exec_line(f"quietly {setup}")
    assert not out.getvalue()
    with pytest.raises(Unsupported, match=reason):
        it.exec_line(f"table {args}")
    assert not out.getvalue()


def test_visible_contents_integer_mean_prints_when_rules_agree(session):
    it, out = session
    it.exec_line("quietly set obs 8")
    it.exec_line("quietly generate byte one = 1")
    it.exec_line("quietly generate int half = cond(_n == 1, 9, 5)")
    it.exec_line("table one, c(mean half)")
    assert out.getvalue().splitlines()[4] == "        1 |        5.5"
