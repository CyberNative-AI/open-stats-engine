"""center (community package) on data of ours.

Witnessed: G1UYL0 evaluation/evaluation_aut/structural logs (file ids 4641917, 4641898, 4641899): `center
varlist` prints nothing and later lines use `c_<name>`. Everything else here pins recorded behaviour
(docs/estimators/center.md) or a refusal.
"""

import io
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine"))

from ose import missing as M  # noqa: E402
from ose import commands  # noqa: E402,F401
from ose.dataset import Dataset, Variable, to_float32  # noqa: E402
from ose.errors import Unsupported  # noqa: E402
from ose.interp import Interp  # noqa: E402

S = M.SYSMISS


def mk(cols, typ="double"):
    vs = [Variable(n, typ, np.asarray(v, dtype=np.float64)) for n, v in cols]
    out = io.StringIO()
    it = Interp(out=out)
    it.ds = Dataset(vs)
    return it, out


def test_plain_form_is_silent_float_and_subtracts_the_mean():
    it, out = mk([("ta", [1.0, 2.0, 4.0, S]), ("tb", [10.0, 20.0, 60.0, S]), ("elev", [0.5, 0.25, 0.125, S])])
    it.dispatch("center t* elev")
    assert out.getvalue() == ""
    assert it.ds.names()[-3:] == ["c_ta", "c_tb", "c_elev"]
    c = it.ds.var("c_ta")
    assert c.type == "float"
    np.testing.assert_array_equal(c.data[:3], to_float32(np.array([1.0, 2.0, 4.0]) - 7.0 / 3.0))
    assert c.data[3] == S
    np.testing.assert_array_equal(it.ds.var("c_tb").data[:3], to_float32(np.array([-20.0, -10.0, 30.0])))


def test_centered_variables_feed_generate():
    it, out = mk([("x", [1.0, 3.0, S])])
    it.dispatch("center x")
    it.dispatch("gen x2 = c_x^2")
    assert out.getvalue() == "(1 missing value generated)\n"
    np.testing.assert_array_equal(it.ds.var("x2").data[:2], [1.0, 1.0])


def test_label_refuses_where_read_and_clears_when_set():
    it, out = mk([("x", [1.0, 3.0])])
    it.dispatch("center x")
    with pytest.raises(Unsupported, match="label written by center"):
        it.dispatch("local l : variable label c_x")
    it.dispatch('label variable c_x "mine"')
    assert it.ds.var("c_x").label == "mine"


def test_label_survives_preserve_restore_as_unwitnessed():
    it, out = mk([("x", [1.0, 3.0])])
    it.dispatch("center x")
    it.dispatch("preserve")
    it.dispatch("restore")
    with pytest.raises(Unsupported, match="label written by center"):
        it.ds.var("c_x").label


@pytest.mark.parametrize("line", [
    "center x, double",
    "center x, prefix(z_)",
    "center x if x > 1",
    "center x in 1",
    "center x [aw=w]",
])
def test_options_if_in_weights_refuse(line):
    it, out = mk([("x", [1.0, 3.0]), ("w", [1.0, 1.0])])
    with pytest.raises(Unsupported):
        it.dispatch(line)
    assert not it.ds.has("c_x")


def test_different_missing_rows_refuse():
    # Per-variable versus casewise means differ here, and no log shows which the package takes.
    it, out = mk([("x", [1.0, 3.0, 5.0]), ("y", [2.0, S, 4.0])])
    with pytest.raises(Unsupported, match="different missing rows"):
        it.dispatch("center x y")
    assert not it.ds.has("c_x") and not it.ds.has("c_y")


def test_existing_target_abbreviation_and_long_name_refuse():
    it, out = mk([("x", [1.0, 3.0]), ("c_x", [0.0, 0.0]), ("longname", [1.0, 2.0])])
    with pytest.raises(Unsupported, match="existing c_"):
        it.dispatch("center x")
    with pytest.raises(Unsupported, match="abbreviated"):
        it.dispatch("center longn")
    it2, _ = mk([("a" * 31, [1.0, 2.0])])
    with pytest.raises(Unsupported, match="longer than 32"):
        it2.dispatch("center " + "a" * 31)


def test_capture_does_not_hide_a_refusal():
    it, out = mk([("x", [1.0, 3.0])])
    with pytest.raises(Unsupported):
        it.dispatch("capture center x, double")
