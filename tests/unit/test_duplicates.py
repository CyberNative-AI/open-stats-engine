"""duplicates drop varlist, force on invented data.

Witnessed (open-list log, one package): the heading, the thousands comma in the count, and the blank lines around
them, for one string variable. Kept rows are checked against a plain first-occurrence reference here; the pandas
`drop_duplicates(keep="first")` comparison is a separate check run in a container (docs/estimators/duplicates.md).
Everything else here pins a refusal.
"""

from collections import Counter
import io
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine"))

from ose import missing as M  # noqa: E402
from ose import commands  # noqa: E402,F401
from ose.dataset import Dataset, Variable  # noqa: E402
from ose.dta import write_dta  # noqa: E402
from ose.errors import StataError, Unsupported  # noqa: E402
from ose.interp import Interp  # noqa: E402

S = M.SYSMISS


def mk(cols):
    vs = []
    for name, values in cols:
        if values and isinstance(values[0], str):
            vs.append(Variable(name, "str20", np.array(values, dtype=object)))
        else:
            vs.append(Variable(name, "double", np.asarray(values, dtype=np.float64)))
    out = io.StringIO()
    it = Interp(out=out)
    it.ds = Dataset(vs)
    return it, out


def first_occurrence(*columns):
    seen, keep = set(), []
    for row, key in enumerate(zip(*columns)):
        if key not in seen:
            seen.add(key)
            keep.append(row)
    return keep


def test_numeric_missing_equal_each_other_and_first_row_kept():
    k = [1.0, 2.0, S, 1.0, S, 2.0, 3.0, M.EXT["a"], M.EXT["a"]]
    v = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0]
    it, out = mk([("k", k), ("v", v)])
    it.dispatch("duplicates drop k, force")
    keep = first_occurrence(k)
    assert it.ds.var("k").data.tolist() == [k[i] for i in keep]
    assert it.ds.var("v").data.tolist() == [v[i] for i in keep]
    assert it.ds.var("v").data.tolist() == [10.0, 20.0, 30.0, 70.0, 80.0]  # `.` and `.a` are different values
    assert out.getvalue() == "\nDuplicates in terms of k\n\n(4 observations deleted)\n"


def test_string_and_two_variable_key():
    s = ["a", "b", "a", "", "", "a", "b"]
    n = [1.0, 1.0, 1.0, S, S, 2.0, 1.0]
    v = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
    it, out = mk([("s", s), ("n", n), ("v", v)])
    it.dispatch("duplicates drop s n, force")
    keep = first_occurrence(s, n)
    assert it.ds.var("v").data.tolist() == [v[i] for i in keep] == [1.0, 2.0, 4.0, 6.0]
    assert out.getvalue() == "\nDuplicates in terms of s n\n\n(3 observations deleted)\n"


def test_string_key_alone():
    s = ["x", "y", "x", "x", "z", "y"]
    it, out = mk([("s", s), ("v", [1.0, 2, 3, 4, 5, 6])])
    it.dispatch("duplicates drop s, force")
    assert it.ds.var("s").data.tolist() == ["x", "y", "z"]
    assert it.ds.var("v").data.tolist() == [1.0, 2.0, 5.0]


def test_count_line_has_a_thousands_separator():
    s = ["a"] * 7532 + ["b"]
    it, out = mk([("region", s)])
    it.dispatch("duplicates drop region, force")
    assert out.getvalue() == ("\nDuplicates in terms of region\n\n(7,531 observations deleted)\n")
    assert it.ds.N == 2


def test_the_row_count_changes_the_row_epoch():
    it, _ = mk([("k", [1.0, 1.0, 1.0, 2.0])])
    before = it.ds.row_epoch
    it.dispatch("duplicates drop k, force")
    assert it.ds.row_epoch == before + 1


def test_quiet_drops_without_printing_and_allows_any_count():
    it, out = mk([("k", [1.0, 1.0, 2.0])])
    it.dispatch("quietly duplicates drop k, force")
    assert out.getvalue() == "" and it.ds.N == 2
    it.dispatch("quietly duplicates drop k, force")  # nothing to delete
    assert out.getvalue() == "" and it.ds.N == 2


def test_no_varlist_with_no_duplicate_row_prints_the_witnessed_block():
    # (0 observations are duplicates) with `Duplicates in terms of all variables` is shown by one package, 51 times
    it, out = mk([("k", [1.0, 2.0, 2.0]), ("s", ["a", "b", "c"])])
    it.dispatch("duplicates drop")
    assert out.getvalue() == "\nDuplicates in terms of all variables\n\n(0 observations are duplicates)\n"
    assert it.ds.N == 3 and it.ds.var("k").data.tolist() == [1.0, 2.0, 2.0]


def test_no_varlist_with_duplicate_rows_refuses():
    it, out = mk([("k", [1.0, 2.0, 2.0]), ("s", ["a", "b", "b"])])
    for line in ("duplicates drop", "duplicates drop, force", "quietly duplicates drop, force"):
        with pytest.raises(Unsupported):
            it.dispatch(line)
    assert it.ds.N == 3 and out.getvalue() == ""


def test_drop_marks_the_row_order_as_unsettled():
    it, _ = mk([("k", [2.0, 1.0, 1.0, 1.0])])
    assert getattr(it.ds, "order_unsettled", None) is None
    it.dispatch("duplicates drop k, force")
    assert "duplicates drop" in it.ds.order_unsettled
    assert it.ds.sortedby == []


def test_drop_on_unsettled_order_refuses_when_the_kept_row_matters():
    # The kept row is the first in the current order. When that order is not settled and a dropped row differs
    # from its kept row in another variable, which row survives is unknown, so the drop refuses before printing.
    it, out = mk([("k", [1.0, 1.0, 1.0, 2.0]), ("v", [5.0, 5.0, 6.0, 7.0])])
    it.ds.order_unsettled = "invented reason"
    with pytest.raises(Unsupported, match="reads row order"):
        it.dispatch("duplicates drop k, force")
    assert out.getvalue() == "" and it.ds.N == 4


def test_drop_on_unsettled_order_proceeds_when_dropped_rows_equal_their_kept_row():
    it, out = mk([("k", [1.0, 1.0, 1.0, 2.0]), ("v", [5.0, 5.0, 5.0, 7.0])])
    it.ds.order_unsettled = "invented reason"
    it.dispatch("duplicates drop k, force")
    assert it.ds.N == 2 and it.ds.var("v").data.tolist() == [5.0, 7.0]
    assert "(2 observations deleted)" in out.getvalue()


@pytest.mark.parametrize("line", [
    "duplicates drop k",                      # documented as an error; message and code unpinned
    "duplicates drop, force",                 # all variables, with force: no open log
    "duplicates drop, nolabel",
    "duplicates drop k if v > 1, force",
    "duplicates drop k in 1/3, force",
    "duplicates drop k, force nolabel",
    "duplicates drop k k, force",
    "duplicates drop _all, force",
    "duplicates drop k*, force",
    "duplicates report",
    "duplicates report k, force",
    "duplicates report k if v > 1",
    "duplicates report k in 1/3",
    "duplicates report k [fw=v]",
    "duplicates report k k",
    "duplicates report k*",
    "duplicates tag k, gen(d)",
    "duplicates list k",
    "duplicates examples k",
])
def test_refuses_at_its_line_and_leaves_the_data(line):
    it, out = mk([("k", [1.0, 1.0, 2.0, 2.0]), ("v", [1.0, 2.0, 3.0, 4.0])])
    with pytest.raises(Unsupported):
        it.dispatch(line)
    assert it.ds.N == 4 and out.getvalue() == ""


def test_report_uses_group_frequencies_and_preserves_dataset_order():
    k = [2, S, 1, 2, 3, 2, M.EXT["a"], S, 3]
    label = ["b", "", "a", "b", "c", "b", "", "", "d"]
    it, out = mk([("k", k), ("label", label)])
    dataset = it.ds
    row_epoch = dataset.row_epoch
    it.dispatch("duplicates report k label")
    expected_groups = Counter(zip(k, label))
    size_counts = Counter(expected_groups.values())
    lines = out.getvalue().splitlines()
    assert lines[:6] == [
        "", "Duplicates in terms of k label", "", "-" * 38,
        "   copies | observations       surplus", "----------+---------------------------",
    ]
    assert lines[-1] == "-" * 38
    assert [tuple(map(int, line.replace("|", "").split())) for line in lines[6:-1]] == [
        (size, size * count, (size - 1) * count) for size, count in sorted(size_counts.items())
    ]
    assert all(len(line) == 38 for line in lines[3:])
    assert it.r == {"N": len(k), "unique_value": len(expected_groups)}
    assert it.ds is dataset
    assert it.ds.var("k").data.tolist() == k and it.ds.var("label").data.tolist() == label
    assert it.ds.row_epoch == row_epoch and it.ds.order_unsettled is None


def test_quiet_report_still_sets_results_and_preserves_sort_order():
    it, out = mk([("k", [3, 1, 1])])
    it.dispatch("sort k")
    it.dispatch("quietly duplicates report k")
    assert out.getvalue() == ""
    assert it.r == {"N": 3, "unique_value": 2}
    assert it.ds.sortedby == ["k"]


def test_report_with_no_observations_refuses_before_printing():
    it, out = mk([("k", [])])
    with pytest.raises(Unsupported, match="no observations"):
        it.dispatch("duplicates report k")
    assert out.getvalue() == ""


def test_abbreviated_variable_name_refuses():
    it, out = mk([("locality", ["a", "a", "b"])])
    with pytest.raises(Unsupported):
        it.dispatch("duplicates drop loc, force")
    assert it.ds.N == 3


def test_unknown_variable_is_the_usual_error():
    it, _ = mk([("k", [1.0, 1.0])])
    with pytest.raises(StataError) as caught:
        it.dispatch("duplicates drop nope, force")
    assert caught.value.rc == 111
    assert it.ds.N == 2


@pytest.mark.parametrize("values", [[1.0, 2.0, 3.0], [1.0, 1.0, 2.0]])
def test_zero_or_one_deletion_with_output_refuses(values):
    # no open log shows `(0 observations are duplicates)` or `(1 observation deleted)`
    it, out = mk([("k", values)])
    with pytest.raises(Unsupported):
        it.dispatch("duplicates drop k, force")
    assert it.ds.N == 3 and out.getvalue() == ""


def test_heading_longer_than_the_line_refuses():
    names = [f"variable_number_{i:02d}" for i in range(8)]
    it, out = mk([(n, [1.0, 1.0, 1.0]) for n in names])
    with pytest.raises(Unsupported):
        it.dispatch("duplicates drop " + " ".join(names) + ", force")
    assert it.ds.N == 3


def test_no_observations_refuses():
    it, _ = mk([("k", [])])
    with pytest.raises(Unsupported):
        it.dispatch("duplicates drop k, force")


# --- row order after the drop is not settled: commands that read it refuse ---------------------------------------


def dropped():
    it, out = mk([("k", [3.0, 1.0, 3.0, 2.0, 1.0, 2.0]), ("v", [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])])
    it.dispatch("quietly duplicates drop k, force")
    return it, out


@pytest.mark.parametrize("line", [
    "gen rowid = _n",
    "gen prev = v[1]",
    "gen prev = v[_n - 1]",
    "keep in 1/2",
    "summarize v in 1/2",
    "replace v = 0 in 1",
    "describe",
    "export excel using data.xlsx",
    "egen first = tag(k)",
    "collapse (first) v, by(k)",
    "collapse (lastnm) v, by(k)",
    "by k: gen n = _n",
    "gen running = sum(v)",
    "by k: gen running = sum(v)",
])
def test_order_readers_refuse_and_change_nothing(line):
    it, _ = dropped()
    before = [v.data.copy() for v in it.ds.vars], it.ds.names()
    with pytest.raises(Unsupported) as caught:
        it.dispatch(line)
    assert "order" in caught.value.msg or "duplicates drop" in caught.value.msg
    assert it.ds.names() == before[1]
    assert all(np.array_equal(a, v.data) for a, v in zip(before[0], it.ds.vars))


def test_save_writes_standard_dta_bytes_and_preserves_the_mark(tmp_path, monkeypatch):
    it, out = dropped()
    it.cwd = str(tmp_path)
    it.dispatch("save marked")
    timestamp = it.ds.timestamp
    monkeypatch.setattr("ose.dta.time.strftime", lambda *_: timestamp)
    it.dispatch("save again")
    assert out.getvalue() == "file marked.dta saved\nfile again.dta saved\n"
    write_dta(it.ds, tmp_path / "plain.dta")
    assert (tmp_path / "marked.dta").read_bytes() == (tmp_path / "plain.dta").read_bytes()
    assert (tmp_path / "again.dta").read_bytes() == (tmp_path / "plain.dta").read_bytes()
    it.dispatch("use again, clear")
    with pytest.raises(Unsupported, match="duplicates drop"):
        it.dispatch("gen rowid = _n")


@pytest.mark.parametrize("line", [
    "gen w = v * 2",
    "summarize v",
    "keep if k > 1",
    "drop if v > 5",
    "collapse (sum) v, by(k)",
    "collapse (mean) v, by(k)",
    "egen m = mean(v), by(k)",
    "sort v",
])
def test_order_blind_commands_still_run(line):
    it, _ = dropped()
    it.dispatch("quietly " + line)


def test_a_sort_on_unique_keys_settles_the_order_and_a_sort_with_ties_does_not():
    it, _ = dropped()
    it.dispatch("sort k")  # k is unique after the drop
    assert it.ds.order_unsettled is None
    it.dispatch("gen rowid = _n")
    assert it.ds.var("rowid").data.tolist() == [1.0, 2.0, 3.0]
    it, _ = mk([("g", [1.0, 1.0, 2.0, 2.0, 2.0]), ("k", [5.0, 4.0, 3.0, 2.0, 1.0])])
    it.dispatch("quietly duplicates drop k, force")  # deletes nothing: marked all the same
    assert it.ds.order_unsettled
    it.dispatch("sort g")  # g has ties: the order inside them is still open
    assert it.ds.order_unsettled
    it.dispatch("sort g k")
    assert it.ds.order_unsettled is None


def test_no_varlist_block_marks_the_order_too():
    it, _ = mk([("k", [1.0, 2.0])])
    it.dispatch("duplicates drop")
    with pytest.raises(Unsupported):
        it.dispatch("gen i = _n")


def test_preserve_and_restore_carry_the_mark_correctly():
    it, _ = dropped()
    it.dispatch("preserve")
    it.dispatch("sort k")
    it.dispatch("quietly gen i = _n")
    it.dispatch("restore")
    with pytest.raises(Unsupported):
        it.dispatch("gen j = _n")
    it.ds.clear()
    assert it.ds.order_unsettled is None


def test_saved_mark_crosses_do_files_in_the_cli(tmp_path):
    (tmp_path / "write.do").write_text(
        "set obs 4\ngen k = mod(_n, 2)\ngen v = 9 + _n\nduplicates drop k, force\nsave marked\n"
    )
    (tmp_path / "read.do").write_text("clear all\nuse marked\ngen rowid = _n\n")
    entry = tmp_path / "main.do"
    entry.write_text("do write.do\ndo read.do\n")
    run = subprocess.run(
        [sys.executable, "-m", "ose", "run", str(entry), "--cwd", str(tmp_path)],
        env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[2] / "engine")},
        capture_output=True, text=True, check=False,
    )
    assert run.returncode == 2
    assert "file marked.dta saved\n" in run.stdout
    assert "_n reads row order:" in run.stderr and "duplicates drop" in run.stderr


def test_use_restores_the_mark_before_qualifiers_and_order_reads(tmp_path):
    it, _ = dropped()
    it.cwd = str(tmp_path)
    it.dispatch("save marked")
    it.dispatch("sort k")
    previous = it.ds
    for line in ("use marked in 1, clear", "use marked if _n == 1, clear"):
        with pytest.raises(Unsupported, match="duplicates drop"):
            it.dispatch(line)
        assert it.ds is previous
    it.dispatch("use marked if k > 1, clear")
    assert it.ds.N == 2
    for line in ("gen x = _n", "gen x = v[1]", "gen x = sum(v)", "keep in 1"):
        with pytest.raises(Unsupported, match="duplicates drop"):
            it.dispatch(line)
    # A visible list of an observation range reads row order, so the mark refuses it too.
    with pytest.raises(Unsupported, match="duplicates drop"):
        it.dispatch("list v in 1/2")
    it.dispatch("sort k")
    it.dispatch("gen x = _n")
    assert it.ds.var("x").data.tolist() == [1., 2.]


def test_file_mark_follows_alias_and_stays_in_its_case(tmp_path):
    it, _ = dropped()
    it.cwd = str(tmp_path)
    it.dispatch("save marked")
    (tmp_path / "alias.dta").hardlink_to(tmp_path / "marked.dta")
    it.dispatch("use alias, clear")
    with pytest.raises(Unsupported, match="duplicates drop"):
        it.dispatch("gen rowid = _n")
    other = Interp(cwd=str(tmp_path), out=io.StringIO())
    other.dispatch("use marked")
    other.dispatch("gen rowid = _n")
    assert other.ds.var("rowid").data.tolist() == [1., 2., 3.]


@pytest.mark.parametrize("replace_by", ["save", "rename", "other writer"])
def test_replaced_file_does_not_inherit_the_previous_mark(tmp_path, replace_by):
    it, _ = dropped()
    it.cwd = str(tmp_path)
    it.dispatch("save marked")
    target = tmp_path / "marked.dta"
    if replace_by == "save":
        it.dispatch("sort k")
        it.dispatch("save marked, replace")
    else:
        old_stat = target.stat()
        other, _ = mk([("k", [7., 8., 9.]), ("v", [1., 2., 3.])])
        replacement = tmp_path / "new.dta" if replace_by == "rename" else target
        write_dta(other.ds, replacement)
        os.utime(replacement, ns=(old_stat.st_atime_ns, old_stat.st_mtime_ns))
        if replace_by == "rename":
            replacement.replace(target)
    it.dispatch("use marked, clear")
    it.dispatch("gen rowid = _n")
    assert it.ds.var("rowid").data.tolist() == [1., 2., 3.]


@pytest.mark.parametrize("marked_side", ["master", "using"])
@pytest.mark.parametrize("operation, master_keys, using_keys, expected_keys, settled", [
    ("merge 1:1 k using other", [2, 1], [3, 1], [1, 2, 3], True),
    ("merge m:1 k using other", [2, 1, 1], [3, 1], [1, 1, 2, 3], False),
    ("merge 1:m k using other", [2, 1], [3, 1, 1], [1, 1, 2, 3], False),
    ("merge m:1 k using other, keep(master)", [2, 1, 1], [3, 1], [2], True),
    ("merge 1:m k using other, keep(using)", [2, 1], [3, 1, 1], [3], True),
    ("append using first other", [2, 1], [3, 1], [2, 1, 0, 3, 1], False),
    ("mmerge k using other.dta", [2, 1, 1], [3, 1, 2], [2, 1, 1, 3], False),
])
def test_combine_reads_and_carries_marks_until_keys_settle_order(
    tmp_path, marked_side, operation, master_keys, using_keys, expected_keys, settled,
):
    it, _ = mk([("k", master_keys), ("v", range(len(master_keys)))])
    it.cwd = str(tmp_path)
    master = it.ds
    using, _ = mk([("k", using_keys), ("w", range(len(using_keys)))])
    first, _ = mk([("k", [0])])
    write_dta(first.ds, tmp_path / "first.dta")
    it.ds = using.ds
    if marked_side == "using":
        it.dispatch("quietly duplicates drop w, force")
    it.dispatch("save other")
    it.ds = master
    if marked_side == "master":
        it.dispatch("quietly duplicates drop v, force")
    it.dispatch(operation)
    assert it.ds.var("k").data.tolist() == expected_keys
    if settled:
        it.dispatch("gen rowid = _n")
        assert it.ds.var("rowid").data.tolist() == list(range(1, it.ds.N + 1))
    else:
        with pytest.raises(Unsupported, match="duplicates drop"):
            it.dispatch("gen rowid = _n")


@pytest.mark.parametrize("line", ["merge m:m k using other"])  # joinby passes the mark on
def test_order_sensitive_joins_refuse(line):
    it, _ = dropped()
    with pytest.raises(Unsupported):
        it.dispatch(line)


def test_sorted_merge_cannot_check_input_order_while_marked(tmp_path):
    it, _ = dropped()
    it.cwd = str(tmp_path)
    it.dispatch("save marked")
    it.dispatch("sort k")
    it.dispatch("save settled")
    with pytest.raises(Unsupported, match="duplicates drop"):
        it.dispatch("merge 1:1 k using marked, sorted")
    it.dispatch("use marked, clear")
    with pytest.raises(Unsupported, match="duplicates drop"):
        it.dispatch("merge 1:1 k using settled, sorted")


def test_reshape_orders_long_and_wide_results_by_unique_keys():
    it, _ = dropped()
    it.dispatch("gen x1 = v")
    it.dispatch("gen x2 = v + 10")
    it.dispatch("reshape long x, i(k) j(period)")
    it.dispatch("gen rowid = _n")
    assert list(zip(*(it.ds.var(name).data for name in ("k", "period", "rowid")))) == [
        (1, 1, 1), (1, 2, 2), (2, 1, 3), (2, 2, 4), (3, 1, 5), (3, 2, 6),
    ]
    it.dispatch("drop rowid")
    it.dispatch("quietly duplicates drop k period, force")
    it.dispatch("reshape wide x, i(k) j(period)")
    it.dispatch("gen rowid = _n")
    assert it.ds.var("k").data.tolist() == [1., 2., 3.]
    assert it.ds.var("rowid").data.tolist() == [1., 2., 3.]
