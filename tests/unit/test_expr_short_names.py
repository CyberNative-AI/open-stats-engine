"""A bare c, r or e in an expression. They are legal variable names as well as the stored-result prefixes, and the
evaluator used to raise error 198 before it looked for a variable. Now a bare name takes the ordinary lookup
(exact name, then unique abbreviation, then scalar); with nothing found it is Unsupported, never a guessed code.
e(...), r(...) and c(...) calls are a separate path and keep working. All values here are invented."""
import io
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "engine"))

from ose import commands  # noqa: E402,F401
from ose.dataset import Dataset, Variable  # noqa: E402
from ose.errors import StataError, Unsupported  # noqa: E402
from ose.interp import Interp  # noqa: E402

VALUES = {
    "e": [6.0, 9.0, 10.0, 21.0, 4.5],
    "r": [1.0, 5.0, 2.0, 8.0, 3.0],
    "x": [2.0, 3.0, 4.0, 7.0, 1.5],
    "q": [0.5, 1.5, -2.0, 4.0, 2.5],
}


def mk(names=("e", "r", "x", "q"), n=5):
    it = Interp(out=io.StringIO())
    it.ds = Dataset([Variable(k, "double", np.array(VALUES[k][:n], dtype=np.float64)) for k in names])
    return it


def col(it, name):
    return list(it.ds.find(name).data)


def test_variable_e_divided_by_another_variable():
    it = mk()
    it.dispatch("gen y = e/x")
    assert col(it, "y") == [a / b for a, b in zip(VALUES["e"], VALUES["x"])]


@pytest.mark.parametrize("name", ["c", "r", "e"])
def test_each_short_name_is_read_as_a_variable(name):
    it = Interp(out=io.StringIO())
    vals = np.array([3.0, 4.0, 5.0])
    it.ds = Dataset([Variable(name, "double", vals), Variable("x", "double", np.array([1.0, 2.0, 4.0]))])
    it.dispatch(f"gen y = {name} + x")
    assert col(it, "y") == [4.0, 6.0, 9.0]


def test_variable_r_in_an_if():
    buf = io.StringIO()
    it = Interp(out=buf)
    it.ds = mk().ds
    it.dispatch("gen y = x if r > 2")
    got = col(it, "y")
    want = [x if r > 2 else None for x, r in zip(VALUES["x"], VALUES["r"])]
    assert [None if g > 1e300 else g for g in got] == want
    it.dispatch("count if r > 2")
    assert buf.getvalue().splitlines()[-1].strip() == "3"


def test_unique_abbreviation_resolves_like_any_other_name():
    it = Interp(out=io.StringIO())
    it.ds = Dataset([Variable("elev", "double", np.array([10.0, 20.0, 30.0])),
                     Variable("x", "double", np.array([2.0, 4.0, 5.0]))])
    it.dispatch("gen y = e/x")
    assert col(it, "y") == [5.0, 5.0, 6.0]


def test_ambiguous_abbreviation_is_the_ordinary_error_not_a_refusal():
    it = Interp(out=io.StringIO())
    it.ds = Dataset([Variable("elev", "double", np.array([1.0, 2.0])),
                     Variable("earn", "double", np.array([3.0, 4.0]))])
    with pytest.raises(StataError) as ei:
        it.dispatch("gen y = e + 1")
    assert not isinstance(ei.value, Unsupported)
    assert ei.value.rc == 111


def test_exact_name_wins_over_abbreviation():
    it = Interp(out=io.StringIO())
    it.ds = Dataset([Variable("e", "double", np.array([1.0, 2.0])),
                     Variable("elev", "double", np.array([100.0, 200.0]))])
    it.dispatch("gen y = e")
    assert col(it, "y") == [1.0, 2.0]


@pytest.mark.parametrize("name", ["c", "r", "e"])
def test_bare_name_with_no_variable_is_unsupported_and_names_the_token(name):
    it = Interp(out=io.StringIO())
    it.ds = Dataset([Variable("x", "double", np.array([1.0, 2.0]))])
    with pytest.raises(Unsupported) as ei:
        it.dispatch(f"gen y = {name} + x")
    assert f"{name} in an expression" in ei.value.what
    assert ei.value.rc == 199
    assert "y" not in [v.name for v in it.ds.vars]


def test_bare_c_under_capture_does_not_set_198():
    it = Interp(out=io.StringIO())
    it.ds = Dataset([Variable("x", "double", np.array([1.0, 2.0]))])
    with pytest.raises(Unsupported):
        it.dispatch("capture gen y = c + x")


def test_a_scalar_of_that_name_still_works():
    it = mk(("x",))
    it.dispatch("scalar e = 2.5")
    it.dispatch("gen y = x * e")
    assert col(it, "y") == [v * 2.5 for v in VALUES["x"]]


def test_e_and_r_calls_still_work_beside_variables_of_the_same_name():
    it = mk(("e", "r", "x", "q"))
    it.dispatch("quietly regress q x")
    it.dispatch("gen n1 = e(N)")
    it.dispatch("gen s1 = e(sample)")
    it.dispatch("quietly summarize x")
    it.dispatch("gen n2 = r(N)")
    it.dispatch("gen mean1 = r(mean)")
    assert col(it, "n1") == [5.0] * 5
    assert col(it, "s1") == [1.0] * 5
    assert col(it, "n2") == [5.0] * 5
    assert np.allclose(col(it, "mean1"), np.mean(VALUES["x"]))
    # and the variable e is untouched by either call
    assert col(it, "e") == VALUES["e"]


def test_c_call_still_works():
    it = mk(("x",))
    it.dispatch("gen y = c(pi)")
    assert np.allclose(col(it, "y"), np.pi)
