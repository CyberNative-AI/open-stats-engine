import io
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine"))

from ose import commands  # noqa: F401
from ose.errors import Unsupported
from ose.interp import Interp


def sort_fixture(tmp_path):
    it = Interp(cwd=str(tmp_path), out=io.StringIO())
    it.dispatch("set obs 4")
    it.dispatch("gen g = mod(_n, 2)")
    it.dispatch("gen id = _n")
    it.dispatch('gen str9 text = "different"')
    it.dispatch('replace text = "same" if id != 3')
    return it


@pytest.mark.parametrize("sort", ["sort g", "gsort -g", "bysort g: gen group = g"])
def test_distinguishable_ties_refuse_only_when_read(tmp_path, sort):
    it = sort_fixture(tmp_path)
    it.dispatch(sort)
    assert it.ds.order_unsettled
    it.dispatch("count if g == 1")
    assert it.r["N"] == 2
    with pytest.raises(Unsupported, match="_n reads row order"):
        it.dispatch("generate row = _n")


@pytest.mark.parametrize("distinct", [False, True])
def test_ties_compare_all_other_columns(tmp_path, distinct):
    it = sort_fixture(tmp_path)
    it.dispatch("drop id")
    if not distinct:
        it.dispatch('replace text = "same"')
    it.dispatch("sort g")
    assert bool(it.ds.order_unsettled) is distinct


def test_stable_sort_preserves_tie_order_and_incoming_mark(tmp_path):
    it = sort_fixture(tmp_path)
    it.dispatch("sort g, stable")
    assert it.ds.var("id").data.tolist() == [2, 4, 1, 3]
    assert it.ds.order_unsettled is None
    it.dispatch("sort id")  # leave the g order, so the next sort g really sorts
    it.dispatch("sort g")
    reason = it.ds.order_unsettled
    assert reason
    it.dispatch("sort g, stable")
    assert it.ds.order_unsettled == reason
    it.dispatch("sort id, stable")  # unique keys fix the order whatever the incoming order was
    assert it.ds.order_unsettled is None


@pytest.mark.parametrize("sort", ["sort g", "gsort g", "bysort g: gen first = _n == 1"])
def test_already_sorted_by_record_is_left_alone(tmp_path, sort):
    it = sort_fixture(tmp_path)
    it.dispatch("sort g id")
    it.dispatch(sort)
    assert it.ds.order_unsettled is None
    assert it.ds.var("id").data.tolist() == [2, 4, 1, 3]
    assert it.ds.sortedby == ["g", "id"]
    it.dispatch("generate row = _n")


def test_already_sorted_keeps_an_incoming_mark(tmp_path):
    it = sort_fixture(tmp_path)
    it.dispatch("sort g")
    reason = it.ds.order_unsettled
    assert reason
    it.dispatch("sort g")
    assert it.ds.order_unsettled == reason


def test_in_order_without_a_sort_record_still_marks(tmp_path):
    it = Interp(cwd=str(tmp_path), out=io.StringIO())
    it.dispatch("set obs 4")
    it.dispatch("gen g = _n > 2")
    it.dispatch("gen id = _n")
    assert it.ds.sortedby == []
    it.dispatch("sort g")
    assert it.ds.order_unsettled


def test_stale_sort_record_sorts_again(tmp_path):
    it = sort_fixture(tmp_path)
    it.dispatch("sort g id")
    it.dispatch("replace g = 1 - g")
    it.dispatch("sort g")
    assert it.ds.var("g").data.tolist() == [0, 0, 1, 1]
    assert it.ds.order_unsettled


def test_descending_gsort_is_never_already_sorted(tmp_path):
    it = sort_fixture(tmp_path)
    it.dispatch("sort g id")
    it.dispatch("gsort -g")
    assert it.ds.order_unsettled


@pytest.mark.parametrize("sort", ["sort id", "gsort -id", "bysort g (id): gen first = _n == 1"])
def test_unique_sort_keys_restore_order(tmp_path, sort):
    it = sort_fixture(tmp_path)
    it.dispatch("sort g")
    assert it.ds.order_unsettled
    it.dispatch(sort)
    assert it.ds.order_unsettled is None
    it.dispatch("generate row = _n")


def test_bysort_reads_order_using_all_sort_keys(tmp_path):
    it = sort_fixture(tmp_path)
    it.dispatch("gen t = g")
    with pytest.raises(Unsupported, match="_n reads row order"):
        it.dispatch("bysort g (t): keep if _n == 1")
