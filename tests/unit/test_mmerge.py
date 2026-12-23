"""mmerge key using FILE.dta on invented data. The expected table text was written by hand from the layout in the
module docstring of ose/commands/mmerge.py; the comparison with the authors' log runs in the open harness."""
import io
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "engine"))

from ose import commands  # noqa: E402,F401
from ose import missing as M  # noqa: E402
from ose.dataset import Dataset, Variable, to_float32  # noqa: E402
from ose.dta import write_dta  # noqa: E402
from ose.errors import Unsupported  # noqa: E402
from ose.interp import Interp  # noqa: E402

WIDE = "-" * 79
SPLIT = "-" * 21 + "+" + "-" * 57
INNER = "  " + "-" * 19 + "+" + "-" * 57
RESULT = " " * 9 + "-" * 12 + "+" + "-" * 57


def col(name, kind, values):
    return Variable(name, kind, to_float32(values) if kind == "float" else np.array(values, dtype=np.float64))


def session(tmp_path, master, **using):
    for name, dataset in using.items():
        write_dta(dataset, tmp_path / (name + ".dta"))
    out = io.StringIO()
    it = Interp(cwd=str(tmp_path), out=out)
    it.ds = master
    it.ds.filename = "wave.dta"
    return it, out


def master_data():
    # grp 1 twice, 2 three times, 4 once (4 is absent from using), two missing keys
    return Dataset([col("grp", "byte", [1, 1, 2, 2, 2, M.SYSMISS, M.SYSMISS]),
                    col("score", "float", [5, 6, 7, 8, 9, 10, 11])])


def using_data(rows=((1, 0.25, 40), (2, 0.75, 120))):
    return Dataset([col("grp", "float", [r[0] for r in rows]), col("share", "float", [r[1] for r in rows]),
                    col("tot", "float", [r[2] for r in rows])])


def test_table_text_and_result(tmp_path):
    it, out = session(tmp_path, master_data(), totals=using_data())
    it.dispatch("mmerge grp using totals.dta")
    expected = ["", WIDE, "merge specs          |", "       matching type | auto",
                "  mv's on match vars | none", "  unmatched obs from | both", SPLIT,
                "  master        file | wave.dta", "                 obs |      7", "                vars |      2",
                "          match vars | grp  (not a key)", INNER,
                "  using         file | totals.dta", "                 obs |      2", "                vars |      3",
                "          match vars | grp  (key)", SPLIT,
                "variable grp does not uniquely identify observations in the master data",
                "result          file | wave.dta", "                 obs |      7",
                "                vars |      6  (including _merge)", RESULT,
                "              _merge |      2  obs matchvar==missing in master data  (code==-1)",
                "                     |      5  obs both in master and using data      (code==3)", WIDE]
    assert out.getvalue().splitlines() == expected
    ds = it.ds
    assert [v.name for v in ds.vars] == ["grp", "score", "share", "tot", "_merge"]
    assert ds.find("tot").data[:5].tolist() == [40, 40, 120, 120, 120]
    assert M.is_missing(ds.find("tot").data[5:]).all()
    assert ds.find("_merge").data.tolist() == [3, 3, 3, 3, 3, -1, -1]
    assert ds.find("grp").type == "byte"          # the key keeps the master's storage type
    assert ds.sortedby == []


def test_common_variable_keeps_master_values_and_is_listed(tmp_path):
    master = Dataset([col("grp", "byte", [1, 1, 2, 2]), col("share", "float", [0.5, 0.5, 0.5, M.SYSMISS])])
    it, out = session(tmp_path, master, totals=using_data())
    master.vars.append(col("dup", "byte", [0, 0, 0, 0]))
    it.dispatch("mmerge grp using totals.dta")
    lines = out.getvalue().splitlines()
    i = lines.index("          match vars | grp  (key)")
    assert lines[i + 1:i + 4] == [INNER, "         common vars | share", SPLIT]
    assert it.ds.find("share").data.tolist()[:4] == [0.5, 0.5, 0.5, M.SYSMISS]


def test_using_only_rows_are_appended_and_a_second_call_replaces_merge(tmp_path):
    it, out = session(tmp_path, master_data(), totals=using_data(((1, 0.1, 10), (2, 0.2, 20), (9, 0.3, 30))),
                      second=Dataset([col("grp", "float", [1, 2, 9]), col("extra", "float", [100, 200, 900])]))
    it.dispatch("mmerge grp using totals.dta")
    assert it.ds.N == 8
    assert it.ds.find("_merge").data.tolist() == [3, 3, 3, 3, 3, -1, -1, 2]
    assert it.ds.find("grp").data[-1] == 9 and M.is_missing(it.ds.find("score").data[-1:]).all()
    only_using = out.getvalue().splitlines()[-3]
    assert only_using.split() == ["|", "1", "obs", "only", "in", "using", "data", "(code==2)"]
    assert only_using == f"{'':21}|{1:>7}  {'obs only in using data':<38}{'(code==2)':>10}"
    out.truncate(0)
    out.seek(0)
    it.dispatch("mmerge grp using second.dta")
    text = out.getvalue().splitlines()
    # the master listing leaves out the _merge of the first call: grp score share tot
    assert "                vars |      4" in text
    assert [line.split() for line in text if "_merge)" in line] == [["vars", "|", "7", "(including", "_merge)"]]
    assert [v.name for v in it.ds.vars] == ["grp", "score", "share", "tot", "extra", "_merge"]
    assert it.ds.find("_merge").data.tolist() == [3, 3, 3, 3, 3, -1, -1, 3]


@pytest.mark.parametrize("line", [
    "mmerge grp using totals.dta, update",              # any option
    "mmerge grp score using totals.dta",                # two keys
    "mmerge grp using totals",                          # no .dta suffix: printed name unwitnessed
    "mmerge grp using totals.dta other.dta",
])
def test_unwitnessed_forms_refuse_before_the_data_change(tmp_path, line):
    it, out = session(tmp_path, master_data(), totals=using_data())
    before = [v.data.copy() for v in it.ds.vars]
    with pytest.raises(Unsupported):
        it.dispatch(line)
    assert out.getvalue() == "" and len(it.ds.vars) == 2
    assert all((a == b).all() for a, b in zip(before, [v.data for v in it.ds.vars]))


def test_master_with_a_key_missing_from_using_refuses(tmp_path):
    it, out = session(tmp_path, master_data(), totals=using_data(((1, 0.1, 10),)))
    with pytest.raises(Unsupported, match="no using match"):
        it.dispatch("mmerge grp using totals.dta")
    assert out.getvalue() == ""


def test_unique_master_and_repeated_using_keys_refuse(tmp_path):
    unique = Dataset([col("grp", "byte", [1, 2, 3]), col("score", "float", [1, 2, 3])])
    it, _ = session(tmp_path, unique, totals=using_data(((1, 0.1, 10), (2, 0.2, 20), (3, 0.3, 30))))
    with pytest.raises(Unsupported, match="identifies observations"):
        it.dispatch("mmerge grp using totals.dta")
    it, _ = session(tmp_path, master_data(), totals=using_data(((1, 0.1, 10), (1, 0.2, 20))))
    with pytest.raises(Unsupported, match="does not identify"):
        it.dispatch("mmerge grp using totals.dta")
    it, _ = session(tmp_path, master_data(), totals=using_data(((M.SYSMISS, 0.1, 10), (1, 0.2, 20), (2, 0.3, 30))))
    with pytest.raises(Unsupported, match="missing match value"):
        it.dispatch("mmerge grp using totals.dta")
