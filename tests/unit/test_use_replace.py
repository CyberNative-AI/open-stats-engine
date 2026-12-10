"""`use ..., replace` loads the file over changed data, as `clear` does.

Census witness (Dataverse census logs, 11-26): 211 echoes of `use ..., replace`, none followed by an error, 114 of them
after a command had changed the data in memory. H0TT9U (open, CC0) opens with it at do-file line 8. Only the full word
is witnessed, so an abbreviation stays refused; without `clear` or `replace`, changed data still refuses with r(4).
"""
import io
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "engine"))

from ose import commands  # noqa: E402,F401
from ose.dataset import Dataset, Variable  # noqa: E402
from ose.dta import write_dta  # noqa: E402
from ose.errors import StataError  # noqa: E402
from ose.interp import Interp  # noqa: E402

import numpy as np  # noqa: E402


def run(src, tmp_path):
    write_dta(Dataset([Variable("x", "double", np.arange(5.0))]), str(tmp_path / "d.dta"))
    p = tmp_path / "t.do"
    p.write_text(src)
    out = io.StringIO()
    it = Interp(cwd=str(tmp_path), out=out)
    it.run_file(str(p))
    return it, out.getvalue()


def test_use_replace_over_changed_data(tmp_path):
    it, _ = run("use d, replace\ngen y = 1\ndrop if x > 2\nuse d.dta, replace\n", tmp_path)
    assert it.ds.N == 5
    assert [v.name for v in it.ds.vars] == ["x"]
    assert it.ds.changed is False


def test_changed_data_without_clear_still_refuses(tmp_path):
    with pytest.raises(StataError, match="dataset in memory has changed"):
        run("use d\ngen y = 1\nuse d\n", tmp_path)


def test_abbreviated_replace_refused(tmp_path):
    with pytest.raises(StataError):
        run("use d, rep\n", tmp_path)
