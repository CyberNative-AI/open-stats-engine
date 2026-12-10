"""Rules 2026-11-24.29, section 6: the `set rmsg on` timing line is clock output, set aside on both sides.

Written from the rule text in docs/matching-rules.md; every log below is invented.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "harness"))
sys.path.insert(0, os.path.dirname(__file__))
import logmatch as L  # noqa: E402
from test_logmatch_rules2 import _log  # noqa: E402


def _rows(exp, act, code=0):
    return L.match_logs(exp, act, exit_code=code)


def test_trailing_timing_line_is_set_aside_and_the_numbers_still_compare():
    exp = _log(("summarize v", ["", "    Variable |        Obs", "           v |         12", "r; t=2.47 16:31:52", ""]))
    act = _log(("summarize v", ["", "    Variable |        Obs", "           v |         12"]))
    r = _rows(exp, act)[0]
    assert r["cls"] == "MATCH" and r["ok"] and r["strict"]
    # the timing line hides nothing: a changed number is still WRONG
    bad = _log(("summarize v", ["", "    Variable |        Obs", "           v |         13"]))
    assert _rows(exp, bad)[0]["cls"] == "WRONG"


def test_a_command_whose_only_output_is_the_timing_line_is_silent_and_needs_a_witness():
    exp = _log(("generate y = 1", ["r; t=0.00 7:08:46", ""]), ("display y", ["1", "r; t=0.00 7:08:46", ""]))
    act = _log(("generate y = 1", []), ("display y", ["1"]))
    rows = _rows(exp, act)
    assert [r["has_output"] for r in rows] == [False, True]
    assert [r["cls"] for r in rows] == ["MATCH", "MATCH"] and rows[0]["ok"]
    # the witness fails when the next output block is WRONG
    act2 = _log(("generate y = 1", []), ("display y", ["2"]))
    rows2 = _rows(exp, act2)
    assert rows2[0]["cls"] == "MATCH" and not rows2[0]["ok"] and rows2[1]["cls"] == "WRONG"


def test_the_whole_trailing_run_goes_blanks_between_included():
    # `if cond cmd` runs cmd inside the if: two timing lines end the block
    exp = _log(("if 1 display 3", ["3", "r; t=0.00 10:01:02", "", "r; t=0.00 10:01:02", ""]))
    act = _log(("if 1 display 3", ["3"]))
    assert _rows(exp, act)[0]["cls"] == "MATCH"


def test_three_decimal_seconds_and_two_digit_hours_have_the_shape():
    for line in ("r; t=0.000 23:59:59", "  r; t=12.34 7:08:46  ", "r; t=105.10 00:00:01"):
        assert L.TIMING_LINE.match(line.strip()), line


def test_other_shapes_are_output():
    for line in ("r; t=0.0 7:08:46", "r; t=2.47 16:31", "r; t=2,47 16:31:52", "r;t=2.47 16:31:52",
                 "r; t=2.47 16:31:52 extra", "r; t=.47 16:31:52"):
        assert not L.TIMING_LINE.match(line.strip()), line
    # a localized decimal mark keeps the line, so the block is WRONG with the numbers equal (rule: not covered)
    exp = _log(("display 1", ["1", "r; t=2,47 16:31:52"]))
    assert _rows(exp, _log(("display 1", ["1"])))[0]["cls"] == "WRONG"


def test_a_timing_shaped_line_earlier_in_the_output_is_compared():
    exp = _log(("display 5", ["r; t=0.00 7:08:46", "5", "r; t=0.00 7:08:46"]))
    assert _rows(exp, _log(("display 5", ["5"])))[0]["cls"] == "WRONG"
    # compared like any output line: equal text matches, other numbers do not
    assert _rows(exp, _log(("display 5", ["r; t=0.00 7:08:46", "5"])))[0]["cls"] == "MATCH"
    assert _rows(exp, _log(("display 5", ["r; t=9.99 1:02:03", "5"])))[0]["cls"] == "WRONG"


def test_an_engine_timing_line_is_set_aside_too_and_earns_nothing_extra():
    exp = _log(("display 1", ["1"]))
    act = _log(("display 1", ["1", "r; t=0.01 9:00:00", ""]))
    r = _rows(exp, act)[0]
    assert r["cls"] == "MATCH" and r["has_output"]
    # a block that is only the engine's timing line is still silent on the authors' side
    exp2 = _log(("generate z = 1", []), ("display 1", ["1"]))
    act2 = _log(("generate z = 1", ["r; t=0.00 9:00:00"]), ("display 1", ["1"]))
    assert [r["cls"] for r in _rows(exp2, act2)] == ["MATCH", "MATCH"]


def test_a_log_without_rmsg_is_unchanged():
    exp = _log(("display 1", ["1"]), ("display 2", ["2"]))
    assert L.drop_timing_run(["1", "", "2"]) == ["1", "", "2"]
    assert [r["cls"] for r in _rows(exp, _log(("display 1", ["1"]), ("display 2", ["2"])))] == ["MATCH", "MATCH"]
