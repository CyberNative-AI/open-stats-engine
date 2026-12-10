"""`continue`, `continue, break` and `exit` inside do-files, on invented inputs."""

import io
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine"))
from ose import commands  # noqa: E402,F401
from ose.errors import Unsupported  # noqa: E402
from ose.interp import Interp  # noqa: E402


def run(tmp_path, text, name="main.do"):
    (tmp_path / name).write_text(text)
    it = Interp(cwd=str(tmp_path), out=io.StringIO())
    it.run_file(str(tmp_path / name), echo=False)
    return it


def test_break_leaves_the_innermost_foreach_after_the_first_hit(tmp_path):
    it = run(tmp_path, "\n".join([
        "set obs 2",
        "gen keep_b = 1",
        "gen keep_c = 2",
        'local found ""',
        "foreach cand in keep_a keep_b keep_c {",
        "    capture confirm variable `cand'",
        "    if !_rc {",
        '        local found "`cand\'"',
        "        continue, break",
        "    }",
        "}",
        'local after "reached"',
    ]))
    assert it.locals["found"] == "keep_b"
    assert it.locals["after"] == "reached"
    assert it.loop_depth == 0


def test_continue_skips_the_rest_of_one_pass(tmp_path):
    it = run(tmp_path, "\n".join([
        'local seen ""',
        "forvalues i = 1/5 {",
        "    if mod(`i', 2) == 0 {",
        "        continue",
        "    }",
        '    local seen "`seen\' `i\'"',
        "}",
    ]))
    assert it.locals["seen"].split() == ["1", "3", "5"]


def test_break_in_a_nested_loop_ends_only_the_inner_loop(tmp_path):
    it = run(tmp_path, "\n".join([
        'local pairs ""',
        "foreach a in 1 2 {",
        "    foreach b in 1 2 3 {",
        "        if `b' == 2 {",
        "            continue, break",
        "        }",
        '        local pairs "`pairs\' `a\'`b\'"',
        "    }",
        "}",
    ]))
    assert it.locals["pairs"].split() == ["11", "21"]


def test_while_reevaluates_its_condition_after_continue_and_stops_on_break(tmp_path):
    it = run(tmp_path, "\n".join([
        "local step = 0",
        'local seen ""',
        "while `step' < 10 {",
        "    local step = `step' + 1",
        "    if `step' == 2 {",
        "        continue",
        "    }",
        "    if `step' == 4 {",
        "        continue, break",
        "    }",
        '    local seen "`seen\' `step\'"',
        "}",
    ]))
    assert it.locals["seen"].split() == ["1", "3"]
    assert it.locals["step"] == "4"


@pytest.mark.parametrize("text", [
    "continue",
    "continue, break",
    "foreach t in 1 2 {\n    capture continue, break\n}",
    "foreach t in 1 2 {\n    capture {\n        continue\n    }\n}",
    "foreach t in 1 2 {\n    continue, nobreak\n}",
    "foreach t in 1 2 {\n    do inner.do\n}",
])
def test_unwitnessed_continue_uses_refuse(tmp_path, text):
    (tmp_path / "inner.do").write_text("continue, break\n")
    with pytest.raises(Unsupported):
        run(tmp_path, text)


def test_exit_ends_the_do_file_without_an_error(tmp_path):
    it = run(tmp_path, 'local a "one"\nexit\nlocal a "two"\n')
    assert it.locals["a"] == "one"
    assert "r(" not in it.transcript.getvalue()


def test_exit_with_a_return_code_is_unsupported(tmp_path):
    with pytest.raises(Unsupported, match="exit with a return code"):
        run(tmp_path, "exit 111\n")


@pytest.mark.parametrize("text", [
    "capture exit\n",
    "capture quietly exit\n",
    "capture {\n    display 1\n    exit\n}\n",
    "capture {\n    foreach k in 1 2 {\n        exit\n    }\n}\n",
], ids=["line", "line-quietly", "block", "block-loop"])
def test_exit_under_capture_is_unsupported(tmp_path, text):
    # No run shows whether exit under capture ends the file or sets _rc, so the engine refuses.
    with pytest.raises(Unsupported, match="exit under capture"):
        run(tmp_path, 'local a "one"\n' + text + 'local a "two"\n')


def test_capture_of_a_do_file_that_exits_follows_the_nested_rule(tmp_path):
    # exit ends inner.do before capture sees anything, so capture records a clean run.
    (tmp_path / "inner.do").write_text('local b "inner"\nexit\nlocal b "after"\n')
    it = run(tmp_path, 'capture do inner.do\nlocal a "caller"\n')
    assert it.locals["a"] == "caller" and it.rc == 0


def test_capture_block_does_not_hide_an_unsupported_command(tmp_path):
    with pytest.raises(Unsupported, match="command notacommand"):
        run(tmp_path, "capture {\n    notacommand x\n}\n")


def echoed(tmp_path, text):
    (tmp_path / "echo.do").write_text(text)
    it = Interp(cwd=str(tmp_path), out=io.StringIO())
    it.run_file(str(tmp_path / "echo.do"))
    lines = [line for line in it.transcript.getvalue().splitlines() if line.strip()]
    return lines[:-1] if lines[-1] == ". " else lines  # the prompt after the last command


def test_do_file_level_if_and_else_echo_every_line_with_a_prompt(tmp_path):
    # Layout from the 51WMNS author log: each line echoed with ". " as it is read,
    # run or not, nested if blocks the same way; output follows its own line.
    assert echoed(tmp_path, "\n".join([
        'local a ""',
        'if "`a\'"=="" {',
        '    local a "x"',
        "    if 1 {",
        '        display "in"',
        "    }",
        "}",
        "else {",
        '    display "no"',
        "}",
    ])) == [
        '. local a ""',
        '. if "`a\'"=="" {',
        '.     local a "x"',
        ".     if 1 {",
        '.         display "in"',
        "in",
        ".     }",
        ". }",
        ". else {",
        '.     display "no"',
        ". }",
    ]


def test_the_line_after_an_empty_loop_line_is_echoed_without_a_number(tmp_path):
    # Numbered empty prompts keep their final space; the next line is unnumbered.
    assert echoed(tmp_path, "foreach k in 1 {\n    local a 1\n\n    local b 2\n    local c 3\n\n\n"
                            "    local d 4\n}\n") == [
        ". foreach k in 1 {",
        "  2.     local a 1",
        "  3. ",
        ".     local b 2",
        "  4.     local c 3",
        "  5. ",
        ". ",
        ".     local d 4",
        "  6. }",
    ]


def test_a_loop_inside_an_if_block_keeps_its_numbered_echo(tmp_path):
    assert echoed(tmp_path, "if 1 {\n    foreach k in 1 2 {\n        display `k'\n    }\n}\n") == [
        ". if 1 {",
        ".     foreach k in 1 2 {",
        "  2.         display `k'",
        "  3.     }",
        "1",
        "2",
        ". }",
    ]
