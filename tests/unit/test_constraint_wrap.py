"""Constraint lines of test/testparm/lincom wrap as paragraphs; lincom names resolve against the model first.

Names and data are invented. Rules: docs/estimators/lincom.md (name lookup) and ose.fmt.constraint_lines (wrap).
"""
import io
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine"))

from ose import commands  # noqa: E402,F401
from ose.dataset import Dataset, Variable  # noqa: E402
from ose.dta import write_dta  # noqa: E402
from ose.errors import Unsupported  # noqa: E402
from ose.fmt import constraint_lines  # noqa: E402
from ose.interp import Interp  # noqa: E402


def write(tmp_path, cols):
    write_dta(Dataset([Variable(k, "double", v) for k, v in cols.items()]), str(tmp_path / "d.dta"))


def run(src, tmp_path, linesize=None):
    p = tmp_path / "t.do"
    p.write_text(src)
    out = io.StringIO()
    it = Interp(cwd=str(tmp_path), out=out)
    if linesize:
        it.set_width(linesize - 1)
    it.run_file(str(p))
    return it, out.getvalue()


def sample(names, n=240, seed=11):
    rng = np.random.default_rng(seed)
    cols = {nm: rng.normal(size=n) for nm in names}
    cols["y"] = sum((i + 1) * 0.15 * cols[nm] for i, nm in enumerate(names)) + rng.normal(size=n)
    return cols


def ols(cols, xs):
    X = np.column_stack([cols[x] for x in xs] + [np.ones(len(cols["y"]))])
    return np.linalg.lstsq(X, cols["y"], rcond=None)[0]


# ---- the wrap itself ----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("width,want", [
    (60, [" ( 1)  aaaa - bbbb + cccc = 0"]),
    (20, [" ( 1)  aaaa - bbbb +", "       cccc = 0"]),               # a kept line may reach the width exactly
    (19, [" ( 1)  aaaa - bbbb", "       + cccc = 0"]),               # one column less moves the sign down
    (15, [" ( 1)  aaaa -", "       bbbb +", "       cccc = 0"]),
])
def test_constraint_lines_fill_greedily_to_the_width(width, want):
    assert constraint_lines(1, "aaaa - bbbb + cccc = 0", width) == want


def test_constraint_lines_two_digit_number_and_a_word_too_wide():
    assert constraint_lines(12, "qq = 0", 40) == [" (12)  qq = 0"]
    assert constraint_lines(1, "z" * 30 + " = 0", 30) is None


# ---- lincom: names resolve against the model before the data ------------------------------------------------------

def test_lincom_name_that_begins_one_coefficient_takes_it_over_an_exact_data_variable(tmp_path):
    cols = sample(["pp", "qqXr", "qqXr_sub", "ss"])
    write(tmp_path, cols)
    it, out = run("use d, clear\nreg y pp ss qqXr_sub, robust\nlincom (pp + qqXr) - ss\n", tmp_path)
    b = ols(cols, ["pp", "ss", "qqXr_sub"])
    assert abs(it.r["estimate"] - (b[0] - b[1] + b[2])) < 1e-10
    assert " ( 1)  pp - ss + qqXr_sub = 0" in out.splitlines()


@pytest.mark.parametrize("src", [
    "reg y pp qqXr_sub qqXr_alt, robust\nlincom pp - qqXr\n",          # begins two coefficient names
    "reg y pp ss, robust\nlincom pp - _c\n",                          # only the constant
    "set varabbrev off\nreg y pp ss qqXr_sub, robust\nlincom pp - qqXr\n",  # no prefixes: the data's qqXr is no coefficient
])
def test_lincom_refuses_names_no_log_resolves(tmp_path, src):
    write(tmp_path, sample(["pp", "qqXr", "qqXr_sub", "qqXr_alt", "ss"]))
    with pytest.raises(Unsupported):
        run("use d, clear\n" + src, tmp_path)


def test_lincom_still_reads_a_data_abbreviation_of_a_coefficient(tmp_path):
    cols = sample(["pp", "longer_name"])
    write(tmp_path, cols)
    it, out = run("use d, clear\nreg y pp longer_name, robust\nlincom longer - pp\n", tmp_path)
    b = ols(cols, ["pp", "longer_name"])
    assert abs(it.r["estimate"] - (b[1] - b[0])) < 1e-10
    assert " ( 1)  - pp + longer_name = 0" in out.splitlines()


# ---- the three printers wrap at the session width ----------------------------------------------------------------

LONG = ["first_long_name", "second_long_name"]


def constraint_block(out):
    lines = out.splitlines()
    i = next(k for k, ln in enumerate(lines) if ln.startswith(" ( 1)  "))
    j = next(k for k in range(i, len(lines)) if lines[k] == "")
    return lines[i:j]


@pytest.mark.parametrize("cmd,want", [
    ("lincom first_long_name - second_long_name",
     [" ( 1)  first_long_name -", "       second_long_name = 0"]),
    ("test first_long_name = second_long_name",
     [" ( 1)  first_long_name -", "       second_long_name = 0"]),
])
def test_long_constraint_wraps_with_indent_not_continuation_marks(tmp_path, cmd, want):
    write(tmp_path, sample(LONG))
    _, out = run(f"use d, clear\nreg y {' '.join(LONG)}\n{cmd}\n", tmp_path, linesize=41)
    assert constraint_block(out) == want


def test_testparm_wraps_a_name_line_only_when_it_passes_the_width(tmp_path):
    names = ["a_name_of_thirty_two_characters_", "short"]
    write(tmp_path, sample(names))
    _, out = run(f"use d, clear\nreg y {' '.join(names)}\ntestparm {' '.join(names)}\n", tmp_path, linesize=41)
    lines = out.splitlines()
    i = lines.index(" ( 1)  a_name_of_thirty_two_characters_")
    assert lines[i + 1:i + 3] == ["       = 0", " ( 2)  short = 0"]
