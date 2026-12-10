"""`local ++name` / `local --name` and the `quietly:` colon spelling: the two forms the open F3 export loops use."""
import io
import os
import re
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "engine"))

from ose import commands  # noqa: E402,F401
from ose.interp import Interp  # noqa: E402


def run(src, tmp_path):
    p = tmp_path / "t.do"
    p.write_text(src)
    out = io.StringIO()
    it = Interp(cwd=str(tmp_path), out=out)
    try:
        it.run_file(str(p))
    except BaseException as e:  # keep the engine's own stop visible to the assertion
        return it, out.getvalue(), e
    return it, out.getvalue(), None


def shown(out):
    """Output lines only: the log's echoed command lines (`. cmd`, `  2. cmd`) and blank lines are dropped."""
    return [l.strip() for l in out.splitlines()
            if l.strip() and not l.startswith(". ") and not re.match(r"\s+\d+\. ", l) and l.strip() != "."]


# --- local ++name / --name --------------------------------------------------------

@pytest.mark.parametrize("start,op,want", [
    ("1", "++", "2"), ("0", "++", "1"), ("-1", "++", "0"), ("5", "--", "4"), ("0", "--", "-1"),
    ("999999999999", "++", "1000000000000"),
])
def test_increment_steps_a_defined_integer_local(tmp_path, start, op, want):
    it, out, err = run(f"local i = {start}\nlocal {op}i\n", tmp_path)
    assert err is None
    assert it.locals["i"] == want


def test_increment_in_a_loop_counts_iterations(tmp_path):
    it, out, err = run("local i = 1\nforeach v in a b c {\n    local seen `seen' `i'\n    local ++i\n}\n", tmp_path)
    assert err is None
    assert it.locals["seen"].split() == ["1", "2", "3"] and it.locals["i"] == "4"


def test_increment_leaves_other_locals_and_globals_alone(tmp_path):
    it, out, err = run("local i = 1\nlocal j = 7\nglobal i 40\nlocal ++i\n", tmp_path)
    assert err is None
    assert (it.locals["i"], it.locals["j"], it.globals["i"]) == ("2", "7", "40")


def test_increment_equals_the_expression_form(tmp_path):
    a, _, _ = run("local i = 3\nlocal ++i\nlocal ++i\n", tmp_path)
    b, _, _ = run("local i = 3\nlocal i = `i' + 1\nlocal i = `i' + 1\n", tmp_path)
    assert a.locals["i"] == b.locals["i"] == "5"


@pytest.mark.parametrize("src", [
    "local ++i\n",                        # undefined macro
    "local x = 1.5\nlocal ++x\n",         # non-integer value
    "local i = 1\nlocal ++ i\n",          # spaced
    "local i = 1\nlocal ++i extra\n",     # trailing text
    "local i abc\nlocal ++i\n",             # non-numeric value
    "local i = 1\nlocal +++i\n",
])
def test_other_spellings_keep_the_old_stop(tmp_path, src):
    # Unwitnessed forms stop (r(198) syntax or r(199) not implemented), and no store moves.
    it, out, err = run(src, tmp_path)
    assert re.search(r"r\(19[89]\)", out)
    assert it.locals.get("i", "1") in ("1", "abc") and it.locals.get("x", "1.5") == "1.5"


def test_increment_finds_a_long_name_by_the_stored_31_characters(tmp_path):
    long = "n" * 40
    it, out, err = run(f"local {long} = 4\nlocal ++{long}\n", tmp_path)
    assert err is None and "r(" not in out
    assert it.locals["n" * 31] == "5" and len(it.locals) == 1


@pytest.mark.parametrize("src,name", [
    ("local i = 999999999999999\nlocal ++i\n", "i"),       # would reach 1e15: the stored text there is not witnessed
    ("local i = -999999999999999\nlocal --i\n", "i"),
])
def test_increment_reaching_1e15_refuses(tmp_path, src, name):
    it, out, err = run(src, tmp_path)
    assert "not implemented" in out and "r(199)" in out
    assert abs(int(it.locals[name])) == 999999999999999


def test_increment_of_a_very_long_digit_string_refuses(tmp_path):
    it, out, err = run("local i " + "9" * 5000 + "\nlocal ++i\n", tmp_path)
    assert "not implemented" in out and "r(199)" in out and it.locals["i"] == "9" * 5000


def test_global_increment_is_not_added(tmp_path):
    it, out, err = run("global i 1\nglobal ++i\n", tmp_path)
    assert it.globals["i"] == "1"


# --- quietly: ----------------------------------------------------------------------

def test_quietly_colon_runs_the_command_and_prints_nothing(tmp_path):
    it, out, err = run("scalar a = 2\nquietly: display 7\ndisplay 8\n", tmp_path)
    assert err is None
    assert shown(out) == ["8"]


@pytest.mark.parametrize("word", ["quietly", "qui", "quietl"])
def test_quietly_colon_abbreviations(tmp_path, word):
    it, out, err = run(f"{word}: scalar a = 3\ndisplay 8\n", tmp_path)
    assert err is None and it.scalars["a"] == 3 and shown(out) == ["8"]


def test_quietly_colon_matches_the_plain_form(tmp_path):
    a = run("quietly scalar a = 3\ndisplay 8\n", tmp_path)
    b = run("quietly: scalar a = 3\ndisplay 8\n", tmp_path)
    assert a[0].scalars == b[0].scalars and shown(a[1]) == shown(b[1])


def test_quietly_colon_restores_output_after_the_command(tmp_path):
    it, out, err = run("quietly: scalar a = 1\ndisplay 5\n", tmp_path)
    assert it.quiet == 0 and shown(out) == ["5"]


@pytest.mark.parametrize("word", ["quietly", "qui", "noisily"])
def test_prefix_colon_with_no_command_stops_as_before(tmp_path, word):
    _, out, _ = run(f"{word}:\ndisplay 5\n", tmp_path)
    assert "r(199)" in out
    assert "5" not in shown(out)


def test_capture_colon_with_no_command_sets_rc_as_before(tmp_path):
    _, out, err = run("capture:\ndisplay _rc\n", tmp_path)
    assert err is None and shown(out) == ["199"]


@pytest.mark.parametrize("word", ["noisily", "noi", "capture", "cap"])
def test_other_prefix_colons_match_the_plain_form(tmp_path, word):
    # Lead ruling: `capture:` and `noisily:` are the same command as the
    # plain prefix; before, `capture: cmd` set _rc 199 without running cmd.
    src = "display 7\nnosuchcmd\ndisplay _rc\n"
    a = run("".join(f"{word} {l}\n" for l in src.splitlines()), tmp_path)
    b = run("".join(f"{word}: {l}\n" for l in src.splitlines()), tmp_path)
    assert shown(a[1]) == shown(b[1]) and type(a[2]) is type(b[2])


def test_quietly_colon_inside_a_loop_body(tmp_path):
    src = "local n = 0\nforeach v in a b {\n    quietly: display 1\n    local n = `n' + 1\n}\ndisplay `n'\n"
    it, out, err = run(src, tmp_path)
    assert err is None and shown(out) == ["2"]
