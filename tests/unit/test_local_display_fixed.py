"""`local name : di %W.Df exp`: the fixed-format macro Figure 6 uses for its coefficient and SE labels.

Expected strings are written out by hand from the format rule (round to D places, right-align in W, keep the
padding); nothing is computed with the code under test."""
import io
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "engine"))

from ose import commands  # noqa: E402,F401
from ose.errors import Unsupported  # noqa: E402
from ose.interp import Interp  # noqa: E402


def local_of(tmp_path, body, name="m"):
    it = Interp(out=io.StringIO())
    p = tmp_path / "t.do"
    p.write_text(body)
    it.run_file(str(p), echo=False)
    return it.locals[name]


@pytest.mark.parametrize("value, text", [
    ("0.07318452", "    0.073"),
    ("0.03998612", "    0.040"),
    ("-0.0827741", "   -0.083"),
    ("-0.0054913", "   -0.005"),
    ("0.09149999", "    0.091"),
    ("-0.09150001", "   -0.092"),
    ("0.04949999", "    0.049"),
    ("0.04950001", "    0.050"),
])
def test_figure6_values(tmp_path, value, text):
    assert local_of(tmp_path, f"local m : di %9.3f {value}\n") == text


def test_other_width_and_places(tmp_path):
    assert local_of(tmp_path, "local m : di %7.2f 3.14159\n") == "   3.14"
    assert local_of(tmp_path, "local m : display %5.1f -2.26\n") == " -2.3"


def test_expression_and_result_value(tmp_path):
    body = "clear\nset obs 1\ngen v = 0.25\nsummarize v\nlocal m : di %9.3f r(mean)\n"
    assert local_of(tmp_path, body) == "    0.250"
    assert local_of(tmp_path, "local m : di %9.3f 1/8 + 0.5\n") == "    0.625"


@pytest.mark.parametrize("body", [
    "local m : di %9.3f 0.0625\n",        # exact binary tie at the cut: rounding rule not witnessed
    "local m : di %9.3f -0.0625\n",
    "local m : di %9.3f .\n",             # missing
    "local m : di %9.3f -0.0001\n",       # negative value that rounds to zero: sign not witnessed
    "local m : di %9.3f -0\n",            # signed zero has the same unwitnessed output
    "local m : di %9.3f 123456789.5\n",   # wider than the format
    "local m : di %09.3f 0.063\n",        # zero fill, not space padding
    "local m : di %9.3g 0.06\n",          # other format kinds
    "local m : di %9.3e 0.06\n",
    "local m : di %9.3f \"text\"\n",      # a string
    "local m : di 0.06\n",                # no format
    "local m : di as text %9.3f 0.06\n",  # extra directives
    "local m : di %9.3f 0.06 %9.3f 0.07\n",
    "local m : di %9.3f\n",
])
def test_unwitnessed_forms_refuse_and_set_nothing(tmp_path, body):
    it = Interp(out=io.StringIO())
    p = tmp_path / "t.do"
    p.write_text("local m keep\n" + body)
    with pytest.raises(Unsupported):
        it.run_file(str(p), echo=False)
    assert it.locals["m"] == "keep"


@pytest.mark.parametrize("body", [
    "global m : di %9.3f 0.063\n",
    "local m `: di %9.3f 0.063'\n",
])
def test_unwitnessed_expansion_contexts_refuse(tmp_path, body):
    it = Interp(out=io.StringIO())
    p = tmp_path / "t.do"
    p.write_text("global m global-before\nlocal m local-before\n" + body)
    with pytest.raises(Unsupported):
        it.run_file(str(p), echo=False)
    assert it.globals["m"] == "global-before"
    assert it.locals["m"] == "local-before"
