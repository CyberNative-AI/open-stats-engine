"""Wrap width after an explicit `set linesize N`: cut at N, not N - 1. Every string here is invented.

Open logs that run `set linesize N` cut at N (29188 at 80, 9N6PBH at 90). The default and the --linesize path
(the harness's header rule + 1) keep cutting at linesize - 1; the controls below hold that.
"""
import io
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "engine"))

import pytest

from ose import commands  # noqa: E402,F401
from ose.__main__ import main  # noqa: E402
from ose.interp import Interp  # noqa: E402


def run(src, tmp_path):
    p = tmp_path / "t.do"
    p.write_text(src)
    out = io.StringIO()
    it = Interp(cwd=str(tmp_path), out=out)
    it.run_file(str(p))
    return it, out.getvalue().splitlines()


def run_cli(src, tmp_path, linesize):
    source, transcript = tmp_path / "t.do", tmp_path / "transcript.txt"
    source.write_text(src)
    assert main(["run", str(source), "--cwd", str(tmp_path), "--transcript", str(transcript),
                 "--linesize", str(linesize)]) == 0
    return transcript.read_text().splitlines()


def show(k):
    """A `display` command whose echo `. display "..."` is k + 12 characters long."""
    return 'display "' + "q" * k + '"'


def echo_of(lines, k):
    """The echo of show(k) and its `> ` continuations."""
    head = ". " + show(k)
    for i, line in enumerate(lines):
        if line.startswith(". display") and head.startswith(line):
            j = i + 1
            while j < len(lines) and lines[j].startswith("> "):
                j += 1
            if "".join([line] + [x[2:] for x in lines[i + 1:j]]) == head:
                return lines[i:j]
    raise AssertionError("echo not found")


# --- explicit set: at width stays whole, one over is cut at N ---------------------------------------------

def test_set_90_at_width_echo_is_one_line(tmp_path):
    _, lines = run("set linesize 90\n" + show(78) + "\n", tmp_path)
    assert [len(x) for x in echo_of(lines, 78)] == [90]


def test_set_90_one_over_width_cuts_at_90(tmp_path):
    _, lines = run("set linesize 90\n" + show(79) + "\n", tmp_path)
    assert [len(x) for x in echo_of(lines, 79)] == [90, 3]
    assert echo_of(lines, 79)[1] == '> "'


def test_set_90_continuations_are_90_wide(tmp_path):
    _, lines = run("set linesize 90\n" + show(200) + "\n", tmp_path)
    assert [len(x) for x in echo_of(lines, 200)] == [90, 90, 36]


def test_set_80_after_wider_linesize_cuts_at_80(tmp_path):
    # the shape of 29188: the header gives the harness 97, the do-file then sets 80
    lines = run_cli("set linesize 80\n" + show(68) + "\n" + show(69) + "\n", tmp_path, linesize=97)
    assert [len(x) for x in echo_of(lines, 68)] == [80]
    assert [len(x) for x in echo_of(lines, 69)] == [80, 3]


def test_set_echo_itself_uses_the_width_before_it(tmp_path):
    # the `set` line is echoed before it runs, so a long one is still cut at the earlier width (79 here)
    _, lines = run("set linesize 90 // " + "w" * 70 + "\n", tmp_path)
    assert [len(x) for x in lines[:2]] == [79, 14]


def test_set_wraps_long_output_at_n(tmp_path):
    it, _ = run("set linesize 80\n", tmp_path)
    it.transcript = out = io.StringIO()
    it.print_wrapped("(note: " + "z" * 80 + ")")
    assert [len(x) for x in out.getvalue().splitlines()] == [80, 10]


# --- preserved controls: default and --linesize cut at linesize - 1 ---------------------------------------

def test_default_path_cuts_at_79(tmp_path):
    it, lines = run("display c(linesize)\n" + show(67) + "\n" + show(68) + "\n", tmp_path)
    assert it.width() == 79
    prompt = lines.index(". display c(linesize)")
    assert lines[prompt + 1] == "79"
    assert [len(x) for x in echo_of(lines, 67)] == [79]
    assert [len(x) for x in echo_of(lines, 68)] == [79, 3]


@pytest.mark.parametrize("linesize", [90, 170])
def test_linesize_option_path_cuts_at_n_minus_1(tmp_path, linesize):
    at_width = linesize - 13
    lines = run_cli(show(at_width) + "\n" + show(at_width + 1) + "\n", tmp_path, linesize)
    assert [len(x) for x in echo_of(lines, at_width)] == [linesize - 1]
    assert [len(x) for x in echo_of(lines, at_width + 1)] == [linesize - 1, 3]


def test_linesize_accessors_keep_their_units_after_set(tmp_path):
    it, lines = run("set linesize 90\ndisplay c(linesize)\n", tmp_path)
    assert it.width() == 90 and it.linesize() == 91
    prompt = lines.index(". display c(linesize)")
    assert lines[prompt + 1] == "90"
