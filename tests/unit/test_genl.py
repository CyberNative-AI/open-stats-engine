"""genl (community command) on data of ours.

Witnessed: 3KKGGB log (Dataverse 6054477, six echoes): `genl newvar=exp` prints nothing, even where `generate`
would report missing values. Values follow `generate`; the label is unwitnessed and refuses on read.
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


def mk():
    out = io.StringIO()
    it = Interp(out=out)
    it.ds = Dataset([Variable("a", "double", np.array([1.0, 4.0, 0.0, S])),
                     Variable("b", "double", np.array([2.0, 2.0, 0.0, 1.0]))])
    return it, out


def test_silent_where_generate_reports_missing_values():
    it, out = mk()
    it.dispatch("genl r=a/b")
    assert out.getvalue() == ""
    it.dispatch("generate g=a/b")
    assert out.getvalue() == "(2 missing values generated)\n"
    r, g = it.ds.var("r"), it.ds.var("g")
    assert r.type == g.type == "float"
    assert np.array_equal(r.data, g.data)
    assert np.array_equal(r.data[:2], to_float32(np.array([0.5, 2.0])))


def test_label_refuses_on_read():
    it, _ = mk()
    it.dispatch("genl lna=log(a+1)")
    with pytest.raises(Unsupported, match="genl"):
        it.ds.var("lna").label


@pytest.mark.parametrize("line", [
    "genl double r=a/b",          # type prefix
    "genl r=a/b if b>1",          # if
    "genl r=a in 1/2",            # in
    "genl r=a, replace",          # options
    "genl r",                     # no expression
    'genl s="x"',                 # string result
])
def test_unwitnessed_forms_refuse(line):
    it, _ = mk()
    with pytest.raises(Unsupported, match="genl"):
        it.dispatch(line)
    assert it.ds.names() == ["a", "b"]


def test_existing_name_errors_like_generate():
    it, _ = mk()
    with pytest.raises(Exception, match="already defined"):
        it.dispatch("genl a=b")
