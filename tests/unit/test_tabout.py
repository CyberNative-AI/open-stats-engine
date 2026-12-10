"""tabout ... using FILE.tex on invented data. Expected text was written by hand from the layout stated in the module
docstring of ose/commands/tabout.py; the comparison with the authors' log runs in the open harness."""
import io
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "engine"))

from ose import commands  # noqa: E402,F401
from ose import missing as M  # noqa: E402
from ose.dataset import Dataset, Variable  # noqa: E402
from ose.errors import StataError, Unsupported  # noqa: E402
from ose.interp import Interp  # noqa: E402

GOOD = "replace style(tex) clab(%)"


def mk(tmp_path, cols, labels=None):
    vs = [Variable(n, "double", np.asarray(v, dtype=np.float64), label=lab, vlabel=vl) for n, v, lab, vl in cols]
    out = io.StringIO()
    it = Interp(cwd=str(tmp_path), out=out)
    it.ds = Dataset(vs, value_labels=labels or {})
    return it, out


def rep(values, counts):
    return np.repeat(np.array(values, dtype=np.float64), counts)


ONE = ("grp", rep([1, 2, 3], [1500, 2, 3]), "Pupil group", "")

ONE_BODY = ["Pupil group&\\% \\\\", "\\hline", "1&1,500.0 \\\\", "2&2.0 \\\\", "3&3.0 \\\\", "Total&1,505.0 \\\\"]


def test_one_way_log_and_file(tmp_path):
    it, out = mk(tmp_path, [ONE])
    it.dispatch(f"tabout grp using t1.tex, {GOOD}")
    assert out.getvalue() == "\nTable output written to: t1.tex\n\n" + "\n".join(ONE_BODY) + "\n\n"
    assert (tmp_path / "t1.tex").read_text() == "\n".join(ONE_BODY) + "\n"


def test_two_way_log_and_file(tmp_path):
    # rows 1 and 2, columns 0 and 1: counts 3, 1 / 0, 2
    cols = [("r", [1, 1, 1, 1, 2, 2], "Row var", ""), ("c", [0, 0, 0, 1, 1, 1], "Col var", "")]
    it, out = mk(tmp_path, cols)
    it.dispatch(f"tabout r c using sub.tex, {GOOD}")
    body = [" & \\multicolumn{3}{c}{Col var} \\\\", "Row var&0&1&Total \\\\", "&\\%&\\%&\\% \\\\", "\\hline",
            "1&3.0&1.0&4.0 \\\\", "2&0.0&2.0&2.0 \\\\", "Total&3.0&3.0&6.0 \\\\"]
    assert out.getvalue() == "\nTable output written to: sub.tex\n\n" + "\n".join(body) + "\n\n"
    assert (tmp_path / "sub.tex").read_text() == "\n".join(body) + "\n"


def test_replace_overwrites_and_missing_rows_drop(tmp_path):
    it, out = mk(tmp_path, [("g", [1, 1, 2, M.SYSMISS, 5], "G", "")])
    (tmp_path / "t.tex").write_text("old")
    it.dispatch(f"tabout g using t.tex, {GOOD}")
    assert (tmp_path / "t.tex").read_text().splitlines()[2:] == ["1&2.0 \\\\", "2&1.0 \\\\", "5&1.0 \\\\", "Total&4.0 \\\\"]


def test_quoted_path_prints_as_written_without_quotes(tmp_path):
    (tmp_path / "out dir").mkdir()
    it, out = mk(tmp_path, [ONE])
    it.dispatch(f'tabout grp using "out dir/t.tex", {GOOD}')
    assert "Table output written to: out dir/t.tex\n" in out.getvalue()
    assert (tmp_path / "out dir" / "t.tex").exists()


@pytest.mark.parametrize("call", [
    "tabout grp using t.tex, replace style(tex)",
    "tabout grp using t.tex, style(tex) clab(%)",
    "tabout grp using t.tex, replace style(csv) clab(%)",
    "tabout grp using t.tex, replace style(tex) clab(%) cells(col)",
    f"tabout grp using t.csv, {GOOD}",
    f"tabout grp using t.tex, {GOOD} npos(row)",
    f"tabout grp if grp > 1 using t.tex, {GOOD}",
    f"tabout grp using t.tex if grp > 1, {GOOD}",
    f"tabout grp [fw=grp] using t.tex, {GOOD}",
    f"tabout grp grp2 s using t.tex, {GOOD}",
    f"tabout s using t.tex, {GOOD}",
    f"tabout lab using t.tex, {GOOD}",
    f"tabout nolab using t.tex, {GOOD}",
    f"tabout special using t.tex, {GOOD}",
    f"tabout frac using t.tex, {GOOD}",
])
def test_unseen_forms_refuse_and_write_nothing(tmp_path, call):
    n = 1505
    it, out = mk(tmp_path, [ONE, ("grp2", [1] * n, "Other", ""), ("lab", [1] * n, "Lab", "vl"),
                            ("nolab", [1] * n, "", ""), ("special", [1] * n, "50% of cases_x", ""),
                            ("frac", [1.5] * n, "Frac", "")], {"vl": {1: "one"}})
    it.ds.add(Variable("s", "str3", np.array(["x"] * n, dtype=object), label="S"))
    with pytest.raises(Unsupported):
        it.dispatch(call)
    assert out.getvalue() == "" and os.listdir(tmp_path) == []


def test_unwritable_directory_is_error_603(tmp_path):
    it, out = mk(tmp_path, [ONE])
    with pytest.raises(StataError) as e:
        it.dispatch(f"tabout grp using nodir/t.tex, {GOOD}")
    assert e.value.rc == 603 and out.getvalue() == ""
