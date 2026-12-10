"""The file `margins, at() saving()` writes, and the notes `append` prints for such files."""

import io
from pathlib import Path
import re
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine"))

from ose import commands  # noqa: E402,F401
from ose.commands.margins_predictions import _saved_pvalue  # noqa: E402
from ose.dataset import Dataset, Variable  # noqa: E402
from ose.dta import read_dta, write_dta  # noqa: E402
from ose.errors import Unsupported  # noqa: E402
from ose.interp import Interp  # noqa: E402

GRID = "margins, at(zone=(9 3 6) switch=(5 2)) saving({name}, replace)"


# Twelve sites with unit noise give p-values in float's normal range; sixty sites with
# little noise give p-values that round to zero at float precision.
MODERATE, SHARP = (12, 1.0), (60, 0.02)


def fitted(tmp_path, sites, noise):
    """A clustered fit with one row per switch-by-zone cell at each site."""
    rng = np.random.default_rng(71)
    row = np.tile(np.arange(6), sites)
    switch = np.where(row < 3, 2, 5)
    zone = np.tile([3, 6, 9], 2 * sites)
    site = np.repeat(np.arange(sites), 6)
    weight = np.array([8, 11, 6, 4, 9, 8])[row] + noise * rng.normal(size=len(site))
    it = Interp(cwd=str(tmp_path), out=io.StringIO())
    it.ds = Dataset([Variable(name, "double", data.astype(float))
                     for name, data in zip(("switch", "zone", "site", "weight"), (switch, zone, site, weight))])
    it.dispatch("regress weight ib5.switch##ib6.zone, cluster(site)")
    return it


def save_grid(tmp_path, shape, name):
    it = fitted(tmp_path, *shape)
    it.dispatch(GRID.format(name=name))
    return it, read_dta(tmp_path / f"{name}.dta")


def test_saved_file_carries_labelled_identifiers_and_float_pvalues(tmp_path):
    it, saved = save_grid(tmp_path, MODERATE, "grid")
    table = it.r["table"]
    assert saved.names() == ["_term", "_atopt", "_at1", "_at2", "_margin", "_pvalue", "_ci_lb", "_ci_ub"]
    assert [var.type for var in saved.vars] == ["byte", "byte", "byte", "byte", "double", "float", "double", "double"]
    # One label per identifier column, each named after its column, _term first.
    assert [(var.name, var.vlabel) for var in saved.vars if var.vlabel] == [("_term", "_term"), ("_atopt", "_atopt")]
    assert list(saved.value_labels) == ["_term", "_atopt"]
    for name in ("_term", "_atopt"):
        assert saved.var(name).data.tolist() == [1] * 6
        assert list(saved.value_labels[name]) == [1]
    assert saved.value_labels["_atopt"][1] == "at(zone=(9 3 6) switch=(5 2))"
    # p-values are the prediction table's, rounded to float storage.
    assert np.all((table[3] > 0) & (table[3] < 1))
    np.testing.assert_array_equal(saved.var("_pvalue").data, table[3].astype(np.float32).astype(float))
    assert not np.array_equal(saved.var("_pvalue").data, table[3])
    for name, row in zip(("_margin", "_ci_lb", "_ci_ub"), (0, 4, 5), strict=True):
        np.testing.assert_array_equal(saved.var(name).data, table[row])


def test_pvalues_that_round_to_zero_at_float_precision_save_as_bytes(tmp_path):
    it, saved = save_grid(tmp_path, SHARP, "sharp")
    p = it.r["table"][3]
    # Positive in double precision, zero at float precision.
    assert np.all(p < 1e-45) and np.all(p.astype(np.float32) == 0)
    assert saved.var("_pvalue").type == "byte"
    assert saved.var("_pvalue").data.tolist() == [0] * 6


@pytest.mark.parametrize(("pvalues", "kind", "stored"), [
    ([0.0, 1e-300, 6e-46], "byte", [0, 0, 0]),
    ([1.0, 0.0], "byte", [1, 0]),
    ([0.5, 1e-300], "float", [0.5, 0]),
    ([0.1, 2e-38], "float", [np.float32(0.1), np.float32(2e-38)]),
])
def test_pvalue_storage_is_the_smallest_exact_type(pvalues, kind, stored):
    var = _saved_pvalue(np.array(pvalues))
    assert var.name == "_pvalue" and var.type == kind
    assert var.data.tolist() == [float(value) for value in stored]


@pytest.mark.parametrize("tiny", [1e-40, 1e-44, 1.1e-38])
def test_pvalues_in_the_subnormal_float_range_refuse(tiny):
    with pytest.raises(Unsupported, match="below float precision's normal range"):
        _saved_pvalue(np.array([0.2, tiny]))


def test_subnormal_refusal_writes_no_file(tmp_path, monkeypatch):
    from ose.commands import margins_predictions

    real = margins_predictions._saved_pvalue
    monkeypatch.setattr(margins_predictions, "_saved_pvalue", lambda p: real(np.append(p[1:], 1e-40)))
    it = fitted(tmp_path, *MODERATE)
    out = io.StringIO()
    it.transcript = out
    with pytest.raises(Unsupported, match="below float precision"):
        it.dispatch(GRID.format(name="grid"))
    assert not (tmp_path / "grid.dta").exists()
    assert "Delta-method" not in out.getvalue()


def notes(lines):
    """Each printed line as (kind, variable or label name)."""
    parsed = []
    for line in lines:
        label = re.fullmatch(r"\(label (\w+) already defined\)", line)
        widen = re.fullmatch(r"\(variable (\w+) was (\w+), now (\w+) to accommodate using data's values\)", line)
        assert label or widen, line
        parsed.append(("label", label[1]) if label else ("widen", widen[1], widen[2], widen[3]))
    return parsed


def test_appending_saved_grids_notes_both_labels_after_the_pvalue_widening(tmp_path):
    save_grid(tmp_path, SHARP, "flat")
    save_grid(tmp_path, SHARP, "flat_again")
    save_grid(tmp_path, MODERATE, "graded")
    out = io.StringIO()
    it = Interp(cwd=str(tmp_path), out=out)
    it.dispatch("use flat, clear")
    out.seek(0)
    out.truncate()
    for name in ("flat_again", "graded"):
        it.dispatch(f"append using {name}")
    assert notes(out.getvalue().splitlines()) == [
        ("label", "_term"), ("label", "_atopt"),
        ("widen", "_pvalue", "byte", "float"), ("label", "_term"), ("label", "_atopt"),
    ]
    assert it.ds.var("_pvalue").type == "float" and it.ds.N == 6 * 3


def write_files(tmp_path):
    """Three small files sharing the labels crop and soil; only the last holds a fractional score."""
    for name, score in (("north", [2, 3]), ("south", [1, 4]), ("east", [0.5, 2])):
        kind = "float" if name == "east" else "byte"
        write_dta(Dataset([Variable("score", kind, np.array(score, dtype=float), vlabel="crop"),
                           Variable("plot", "byte", np.array([1.0, 2.0]), vlabel="soil")],
                          value_labels={"crop": {1: f"{name} wheat"}, "soil": {1: "loam"}}),
                  tmp_path / f"{name}.dta")


def appended(tmp_path, command):
    write_files(tmp_path)
    out = io.StringIO()
    it = Interp(cwd=str(tmp_path), out=out)
    it.dispatch("use north, clear")
    out.seek(0)
    out.truncate()
    it.dispatch(command)
    return it, notes(out.getvalue().splitlines())


SHARED = [("label", "crop"), ("label", "soil")]
WIDEN = ("widen", "score", "byte", "float")


def test_each_append_prints_one_note_per_label_already_in_memory(tmp_path):
    it, printed = appended(tmp_path, "append using south")
    assert printed == SHARED
    # Memory keeps its own definition.
    assert it.ds.value_labels["crop"] == {1: "north wheat"}


def test_storage_notes_come_before_label_notes(tmp_path):
    it, printed = appended(tmp_path, "append using east")
    assert printed == [WIDEN, *SHARED]
    assert it.ds.var("score").type == "float"


def test_several_using_files_print_their_notes_file_by_file(tmp_path):
    it, printed = appended(tmp_path, "append using south east")
    assert printed == [*SHARED, WIDEN, *SHARED]
    assert it.ds.N == 6


def test_nolabel_prints_no_label_note(tmp_path):
    it, printed = appended(tmp_path, "append using east, nolabel")
    assert printed == [WIDEN]


def test_a_label_new_to_memory_prints_nothing_until_it_is_defined(tmp_path):
    write_files(tmp_path)
    out = io.StringIO()
    it = Interp(cwd=str(tmp_path), out=out)
    it.ds = Dataset([Variable("score", "byte", np.array([4.0]))], value_labels={"soil": {1: "clay"}})
    it.dispatch("append using north south")
    # north: only soil is in memory; south: both are, crop from north.
    assert notes(out.getvalue().splitlines()) == [("label", "soil"), *SHARED]
    assert it.ds.value_labels == {"soil": {1: "clay"}, "crop": {1: "north wheat"}}


def test_a_label_no_appended_variable_uses_prints_nothing(tmp_path):
    write_files(tmp_path)
    write_dta(Dataset([Variable("plot", "byte", np.array([3.0]))],
                      value_labels={"crop": {1: "spare"}, "soil": {1: "sand"}}), tmp_path / "west.dta")
    it, printed = appended(tmp_path, "append using west")
    assert printed == []
    # keep() leaves out score, the only variable that uses crop.
    it, printed = appended(tmp_path, "append using south, keep(plot)")
    assert printed == [("label", "soil")]
