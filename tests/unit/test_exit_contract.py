"""io-contract with the held-out scorer: exit codes and the transcript's last line."""
import os
import subprocess
import sys

import pytest

ENGINE = os.path.join(os.path.dirname(__file__), "..", "..", "engine")


def _run(tmp_path, src):
    do = tmp_path / "t.do"
    do.write_text(src)
    tr = tmp_path / "t.log"
    p = subprocess.run([sys.executable, "-s", "-m", "ose", "run", str(do), "--cwd", str(tmp_path),
                        "--transcript", str(tr)], env=dict(os.environ, PYTHONPATH=os.path.abspath(ENGINE)),
                       capture_output=True, text=True)
    return p.returncode, tr.read_text().rstrip("\n").split("\n")[-1]


def test_clean_run(tmp_path):
    assert _run(tmp_path, "display 1\n")[0] == 0


def test_unsupported_not_swallowed_by_capture(tmp_path):
    code, last = _run(tmp_path, "capture frobnicate x\ndisplay 2\n")
    assert code == 2 and last == "** ose: unsupported: frobnicate"


def test_shell_refused(tmp_path):
    code, last = _run(tmp_path, "!ls\n")
    assert code == 2 and last == "** ose: unsupported: shell"


def test_runtime_error(tmp_path):
    code, last = _run(tmp_path, "display x\n")
    assert code == 1 and last.startswith("** ose: error:")


def test_unbuilt_command_under_by_is_unsupported(tmp_path):
    # Witnessed in HNPXO1 08_table8: an unbuilt command under bysort stopped with r(199) and exit 1 before this fix.
    code, last = _run(tmp_path, "set obs 2\ngen g = 1\nbysort g: frobnicate x\n")
    assert code == 2 and last.startswith("** ose: unsupported:")


def test_unbuilt_estimator_option_is_unsupported(tmp_path):
    model = ("set obs 40\ngen f = mod(_n, 4)\ngen g = mod(floor((_n - 1)/4), 5)\n"
             "gen x = mod(_n*_n, 17)\ngen y = 3*x + mod(_n*_n*_n, 11)\n"
             "reghdfe y x, absorb(f g) cluster(f)")
    assert _run(tmp_path, model + "\n")[0] == 0
    code, last = _run(tmp_path, model + " noconstant\n")
    assert code == 2 and last.startswith("** ose: unsupported:")


@pytest.mark.parametrize("capture", [
    "capture {\n    frobnicate x\n}",
    "capture {\n    capture {\n        frobnicate x\n    }\n}",
    "capture do inner.do",
    "capture {\n    do inner.do\n}",
], ids=["block", "nested-block", "line-do", "block-do"])
def test_capture_propagates_unsupported_stop(tmp_path, capture):
    (tmp_path / "inner.do").write_text("frobnicate x\n")
    source = f'{capture}\ndisplay "after capture"\n'
    assert _run(tmp_path, source) == (2, "** ose: unsupported: frobnicate")
    assert 'display "after capture"' not in (tmp_path / "t.log").read_text()


@pytest.mark.parametrize("command", ["display missing_score", "do inner.do"])
def test_capture_block_keeps_runtime_return_code(tmp_path, command):
    (tmp_path / "inner.do").write_text("display missing_score\n")
    source = (
        f'capture {{\n    {command}\n    display "after error"\n}}\n'
        'display "caught=" _rc\n'
        'capture {\n    display "quiet success"\n}\n'
        'display "reset=" _rc\n'
    )
    assert _run(tmp_path, source)[0] == 0
    lines = (tmp_path / "t.log").read_text().splitlines()
    assert "caught=111" in lines
    assert "reset=0" in lines
    assert "r(111);" not in lines
    assert "after error" not in lines
    assert "quiet success" not in lines


def _transcript(tmp_path):
    return (tmp_path / "t.log").read_text().splitlines()


def test_bare_exit_ends_the_do_file_cleanly(tmp_path):
    # Invented shape of a replication file that stops before writing its log: data, a summary, exit, then a log.
    (tmp_path / "w.csv").write_text("w\n4\n9\n14\n")
    source = ('import delimited "w.csv", clear\nsummarize w\nexit\n'
              'log using "out.txt", text replace\nsummarize w\nlog close\n')
    code, last = _run(tmp_path, source)
    lines = _transcript(tmp_path)
    assert code == 0
    assert last == ". exit" and lines[-1] == ". exit"
    assert not any(line.startswith(("r(", "** ose:")) for line in lines)
    assert "log using" not in "\n".join(lines)
    assert not (tmp_path / "out.txt").exists()


@pytest.mark.parametrize("line", ["exit 0", "quietly exit", "noisily exit"])
def test_exit_forms_that_end_the_do_file(tmp_path, line):
    code, last = _run(tmp_path, f'display "before"\n{line}\ndisplay "after"\n')
    assert code == 0
    assert "after" not in _transcript(tmp_path)


@pytest.mark.parametrize("line", ["exit 111", "exit, clear", "exit 0, clear"])
def test_exit_with_a_return_code_or_options_is_unsupported(tmp_path, line):
    assert _run(tmp_path, f'{line}\ndisplay "after"\n') == (2, "** ose: unsupported: exit")
    assert "after" not in _transcript(tmp_path)


def test_exit_in_a_nested_do_file_returns_to_the_caller(tmp_path):
    (tmp_path / "inner.do").write_text('display "inner start"\nexit\ndisplay "inner after"\n')
    code, _ = _run(tmp_path, 'do inner.do\ndisplay "caller after"\n')
    lines = _transcript(tmp_path)
    assert code == 0
    assert "inner start" in lines and "inner after" not in lines
    assert "end of do-file" in lines and "caller after" in lines


def test_exit_inside_a_loop_ends_the_do_file(tmp_path):
    source = ('foreach k in 1 2 3 {\n    display "pass `k\'"\n    if `k\' == 2 {\n        exit\n    }\n}\n'
              'display "after loop"\n')
    assert _run(tmp_path, source)[0] == 0
    lines = _transcript(tmp_path)
    assert "pass 1" in lines and "pass 2" in lines
    assert "pass 3" not in lines and "after loop" not in lines


@pytest.mark.parametrize("capture", [
    "capture exit",
    "capture quietly exit",
    "capture {\n    display 1\n    exit\n}",
    "capture {\n    foreach k in 1 2 {\n        exit\n    }\n}",
], ids=["line", "line-quietly", "block", "block-loop"])
def test_exit_under_capture_is_unsupported(tmp_path, capture):
    # No run shows whether exit under capture ends the file or sets _rc, so the engine refuses.
    assert _run(tmp_path, f'{capture}\ndisplay "after capture"\n') == (2, "** ose: unsupported: exit")
    assert 'display "after capture"' not in "\n".join(_transcript(tmp_path))


def test_capture_of_a_do_file_that_exits_follows_the_nested_rule(tmp_path):
    # exit ends inner.do before capture sees anything, so capture records a clean run.
    (tmp_path / "inner.do").write_text('display "inner start"\nexit\ndisplay "inner after"\n')
    assert _run(tmp_path, 'capture do inner.do\ndisplay "caller rc=" _rc\n')[0] == 0
    lines = _transcript(tmp_path)
    assert "caller rc=0" in lines and "inner after" not in lines
