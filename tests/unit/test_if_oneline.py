"""One-line `if exp command`: the expression is the longest prefix that parses (invented inputs).

The census has 136 one-line `if` echoes with a spaced operator after the first word (`if $flag == 1 use …`);
the earlier splitter cut those after the first word and failed with r(199).
"""

import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine"))
from ose import commands  # noqa: E402,F401
from ose.interp import Interp  # noqa: E402


def run(tmp_path, text):
    (tmp_path / "main.do").write_text(text)
    it = Interp(cwd=str(tmp_path), out=io.StringIO())
    it.run_file(str(tmp_path / "main.do"), echo=False)
    return it


def test_spaced_comparison_runs_the_command_when_true(tmp_path):
    it = run(tmp_path, "\n".join([
        "global pick 2",
        'if $pick == 2 local got "two"',
        'if $pick == 1 local other "one"',
    ]) + "\n")
    assert it.locals["got"] == "two"
    assert "other" not in it.locals


def test_compound_condition_and_string_comparison(tmp_path):
    it = run(tmp_path, "\n".join([
        "local a = 1",
        "local b = 3",
        'global stem ""',
        "if `a' == 1 & `b' > 2 local both = `a' + `b'",
        'if "$stem" == "" global stem "panel_base"',
    ]) + "\n")
    assert it.locals["both"] == "4"
    assert it.globals["stem"] == "panel_base"


def test_unspaced_condition_still_splits(tmp_path):
    it = run(tmp_path, "local k = 0\nif `k'==0 local z = 5 - 2\n")
    assert it.locals["z"] == "3"


def test_matrix_element_condition(tmp_path):
    it = run(tmp_path, "matrix Q = (1, 7)\nif Q[1,2] == 7 local seen = Q[1,2] * 2\n")
    assert it.locals["seen"] == "14"
