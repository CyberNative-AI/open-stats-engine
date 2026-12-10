"""Appendix output on invented data and filenames.

Screen layout sources: 2753813:734–775, 793–804, 822–836 and
13891995:3628–3648. Graph save notes: 10871674:46–56.
"""

from io import StringIO
from pathlib import Path
import sys
from xml.etree import ElementTree

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine"))

from ose import commands  # noqa: E402,F401
from ose import missing as M  # noqa: E402
from ose.dataset import Dataset, Variable  # noqa: E402
from ose.errors import StataError, Unsupported  # noqa: E402
from ose.interp import Interp  # noqa: E402


def _interpreter(path):
    out = StringIO()
    it = Interp(cwd=str(path), out=out)
    it.ds = Dataset([
        Variable("reading", "double", np.array([2., 4., 6., M.SYSMISS, 8.]), label="Reading {°C}"),
        Variable("index_long_record", "double", np.array([M.EXT["a"], 3., 9., M.SYSMISS, 3.])),
        Variable("group", "byte", np.array([2., 1., M.EXT["a"], 9., 1.]), vlabel="groups"),
    ])
    it.ds.value_labels = {"groups": {1: "First", 2: "Long row label", 9: "Beyond index 42"}}
    return it, out


def test_standalone_tabstat_uses_the_requested_column_order(tmp_path):
    it, out = _interpreter(tmp_path)
    it.dispatch("tabstat reading index_long_record, stats(n min mean max) columns(s)")
    assert [line.split() for line in out.getvalue().splitlines()] == [
        [],
        # The older release's lowercase wording, as for every statistics list (decisions, tabstat wording).
        ["variable", "|", "N", "min", "mean", "max"],
        ["-------------+----------------------------------------"],
        ["reading", "|", "4", "2", "5", "8"],
        ["index_long~d", "|", "3", "3", "5", "9"],
        ["------------------------------------------------------"],
    ]
    assert not it.e


def test_summary_posts_per_variable_values_and_writes_rtf(tmp_path):
    it, out = _interpreter(tmp_path)
    it.dispatch("estpost summ reading index_long_record")
    panels = out.getvalue().split("\n\n")
    # Six cells would render an 80-column rule in a 79-column session.
    assert max(map(len, out.getvalue().splitlines())) <= 79
    assert panels[0].splitlines()[1].split() == ["|", "e(count)", "e(sum_w)", "e(mean)", "e(Var)", "e(sd)"]
    assert panels[0].splitlines()[3].split() == ["reading", "|", "4", "4", "5", "6.666667", "2.581989"]
    assert panels[1].splitlines()[0].split() == ["|", "e(min)", "e(max)", "e(sum)"]
    assert panels[1].splitlines()[3].split() == ["index_long~d", "|", "3", "9", "15"]
    np.testing.assert_equal(it.e["count"], [[4, 3]])
    np.testing.assert_equal(it.e["sum_w"], [[4, 3]])
    np.testing.assert_equal(it.e["mean"], [[5, 5]])
    np.testing.assert_allclose(it.e["Var"], [[20/3, 12]])
    it.dispatch("matrix totals = e(sum)")
    np.testing.assert_equal(it.matrices["totals"].a, [[20, 15]])

    it.dispatch('esttab using "table draft.rtf", replace t(3) cells("mean(fmt(2)) sd min max") nomtitle nonumber label')
    table = (tmp_path / "table draft.rtf").read_text()
    assert table.startswith(r"{\rtf1")
    assert table.count(r"\trowd") == 3
    assert r"Reading \{\u176?C\}\cell 5.00\cell 2.582\cell 2.000\cell 8.000\cell " in table
    assert "(1)" not in table and "summarize" not in table
    assert out.getvalue().splitlines()[-1] == "(output written to table draft.rtf)"


def test_tabulation_posts_counts_and_cumulative_values(tmp_path):
    it, out = _interpreter(tmp_path)
    it.dispatch("estpost tabulate group")
    lines = out.getvalue().splitlines()
    assert lines[1].split() == ["group", "|", "e(b)", "e(pct)", "e(cumpct)"]
    assert lines[3].split() == ["First", "|", "2", "50", "50"]
    assert lines[4].split() == ["Long_row_l~l", "|", "1", "25", "75"]
    assert lines[5].split() == ["Beyond_in~42", "|", "1", "25", "100"]
    assert lines[-1].split() == ["Total", "|", "4", "100"]
    it.dispatch("matrix counts = e(b)")
    np.testing.assert_equal(it.matrices["counts"].a, [[2, 1, 1, 4]])
    np.testing.assert_equal(it.e["pct"], [[50, 25, 25, 100]])
    np.testing.assert_equal(it.e["cumpct"], [[50, 75, 100, M.SYSMISS]])

    it.dispatch("esttab using counts.rtf, replace")
    original = (tmp_path / "counts.rtf").read_bytes()
    assert rb"Long_row_label\cell 1.000\cell " in original
    prior = out.getvalue()
    with pytest.raises(StataError, match="already exists"):
        it.dispatch("esttab using counts.rtf")
    assert (tmp_path / "counts.rtf").read_bytes() == original
    assert out.getvalue() == prior


@pytest.mark.parametrize("line", [
    "estpost summarize reading if group == 1",
    "estpost summarize reading [fw=group]",
    "estpost tabulate group reading",
    "estpost tabulate group, missing",
    'esttab using counts.rtf, replace cells("median")',
    "esttab using counts.rtf, append",
    "esttab using counts.rtf trailing",
])
def test_unsupported_forms_leave_results_and_files_untouched(tmp_path, line):
    it, out = _interpreter(tmp_path)
    it.dispatch("estpost tabulate group")
    prior, printed = it.e, out.getvalue()
    with pytest.raises(Unsupported):
        it.dispatch(line)
    assert it.e is prior and out.getvalue() == printed
    assert not list(tmp_path.iterdir())


def test_graph_save_writes_the_current_scene_and_preserves_old_file(tmp_path):
    it, out = _interpreter(tmp_path)
    it.dispatch('histogram reading, bin(2) title("Station")')
    it.dispatch('graph save "Station draft", replace')
    it.dispatch("graph export same.svg")
    graph = tmp_path / "Station draft.gph"
    original = graph.read_bytes()
    comment, svg = original.split(b"\n", 1)
    assert b"Open Stats Engine" in comment and b"not a vendor .gph file" in comment
    assert svg == (tmp_path / "same.svg").read_bytes()
    assert "Station" in "".join(ElementTree.fromstring(original).itertext())
    assert out.getvalue().splitlines()[1:3] == [
        "(file Station draft.gph not found)", "file Station draft.gph saved",
    ]

    it.dispatch('histogram reading, bin(3) title("Revised")')
    prior = out.getvalue()
    with pytest.raises(StataError, match="already exists") as error:
        it.dispatch('graph save "Station draft.gph"')
    assert error.value.rc == 602
    assert out.getvalue() == prior and graph.read_bytes() == original
    it.dispatch('graph save "Station draft.gph", replace')
    assert b"Revised" in graph.read_bytes()
    assert out.getvalue()[len(prior):] == "file Station draft.gph saved\n"
    it.dispatch("graph save new")
    assert (tmp_path / "new.gph").exists()


def test_new_files_are_written_where_python_has_no_hard_links(tmp_path, monkeypatch):
    # The browser page's Python has no os.link at all.
    import os
    from ose.commands.core import write_output
    monkeypatch.delattr(os, "link")
    it, _ = _interpreter(tmp_path)
    it.dispatch('histogram reading, bin(2) title("Station")')
    it.dispatch("graph save browser")
    assert b"Station" in (tmp_path / "browser.gph").read_bytes()
    with pytest.raises(FileExistsError):
        write_output(str(tmp_path / "browser.gph"), b"other", replace=False)
    assert b"Station" in (tmp_path / "browser.gph").read_bytes()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["browser.gph"]


def test_graph_save_requires_a_current_graph_and_keeps_foreign_graphs_out(tmp_path):
    it, _ = _interpreter(tmp_path)
    target = tmp_path / "foreign.gph"
    target.write_bytes(b"foreign graph")
    with pytest.raises(StataError, match="no graphs in memory"):
        it.dispatch("graph save foreign.gph, replace")
    for command in ("graph use foreign.gph", "graph combine foreign.gph", "graph save foreign, asis"):
        with pytest.raises(Unsupported):
            it.dispatch(command)
    assert target.read_bytes() == b"foreign graph"
