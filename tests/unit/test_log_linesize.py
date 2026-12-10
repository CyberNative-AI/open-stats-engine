"""The author's line width read off a log: header rule first, else the width at which echoes were cut (invented logs)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "harness"))

from run import echo_wrap_linesize, log_linesize  # noqa: E402


def cut_echo(width, n):
    out = []
    for i in range(n):
        text = f". regress outcome_{i} " + "regressor " * 40
        out += [text[:width], "> " + text[width:]]
        out += ["", "some output", ""]
    return out


def test_header_rule_wins_over_echo_cuts():
    head = ["-" * 99, "      name:  <unnamed>", "-" * 99, ""]
    assert log_linesize("\n".join(head + cut_echo(89, 20))) == 100


def test_headerless_log_reads_the_echo_cut():
    assert log_linesize("\n".join(cut_echo(136, 12))) == 137


def test_author_line_breaks_are_not_cuts():
    lines = cut_echo(136, 10)
    for i in range(15):
        lines += [f". twoway (scatter y{i} x) ///", "> (line y x)", ""]
    assert echo_wrap_linesize(lines) == 137
    lines += [". graph bar a /*", "> */ b"] * 20
    assert echo_wrap_linesize(lines) == 137


def test_too_few_or_split_cuts_stay_default():
    assert log_linesize("\n".join(cut_echo(136, 9))) is None
    assert echo_wrap_linesize(cut_echo(136, 10) + cut_echo(120, 10)) is None
    assert echo_wrap_linesize([". display 1", "1"]) is None
