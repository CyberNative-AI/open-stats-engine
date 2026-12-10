"""`c(name)', `r(name)', `e(name)' in macro text expand to the stored value (they expanded to nothing before)."""

import io
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine"))

from ose.errors import Unsupported  # noqa: E402
from ose.interp import Interp  # noqa: E402
from ose import commands  # noqa: E402,F401


def session(tmp_path):
    out = io.StringIO()
    it = Interp(cwd=str(tmp_path), out=out)
    for line in ("clear", "set obs 4", "gen x = _n", "quietly summarize x"):
        it.dispatch(line)
    return it


def test_r_and_c_results_expand_in_macro_text(tmp_path):
    it = session(tmp_path)
    assert it.macro.expand("`r(N)' `r(mean)' `r(max)'") == "4 2.5 4"
    assert it.macro.expand('"`c(pwd)\'"') == f'"{tmp_path}"'
    assert it.macro.expand("[`c(os)']") == "[Unix]"
    assert it.macro.expand("`c(N)'") == "4"


def test_global_built_from_c_pwd(tmp_path):
    it = session(tmp_path)
    it.exec_line('global root "`c(pwd)\'"')
    assert it.globals["root"] == str(tmp_path)


def test_missing_result_expands_to_nothing_and_a_local_still_wins_its_name(tmp_path):
    it = session(tmp_path)
    assert it.macro.expand("<`r(nosuch)'>") == "<>"
    it.locals["r"] = "kept"
    assert it.macro.expand("`r'") == "kept"


def test_matrix_and_internal_results_refuse(tmp_path):
    it = session(tmp_path)
    it.dispatch("gen y = x * x")
    it.dispatch("quietly regress y x")
    with pytest.raises(Unsupported):
        it.macro.expand("`e(b)'")
    with pytest.raises(Unsupported):
        it.macro.expand("`e(_sample)'")
    with pytest.raises(Unsupported):
        it.macro.expand("`c(nosuchsetting)'")
