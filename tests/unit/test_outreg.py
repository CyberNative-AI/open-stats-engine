"""Formatted outreg snapshots, using invented estimates and labels."""
import io
import re
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine"))

from ose import commands  # noqa: E402,F401
from ose.errors import StataError, Unsupported  # noqa: E402
from ose.interp import Interp  # noqa: E402

STORE = ('outreg, keep(x) rtitle("Sample row") stats(b) noautosumm '
         'store(item) starlevels(8 4 2) starloc(1)')
APPEND = 'outreg, replay(listing) append(item) ctitles("", Effect) store(listing) note("")'
EXPORT = 'outreg using "my results.doc", replay(listing) replace'


def set_fit(it, b, p):
    df = 27
    se = abs(b) / stats.t.isf(p / 2, df)
    it.e = {"cmd": "regress", "vce": "robust", "depvar": "outcome", "df_r": df,
            "_colnames": ["x", "_cons"], "_b": np.array([b, 0.0]), "V": np.diag([se ** 2, 1])}


@pytest.fixture
def it(tmp_path):
    it = Interp(cwd=str(tmp_path), out=io.StringIO())
    set_fit(it, 1.1254, 0.031)
    return it


@pytest.mark.parametrize(("cutoff", "below", "above"), [
    (.08, "*", ""),
    (.04, "**", "*"),
    (.02, "***", "**"),
])
def test_stars_use_unrounded_fit(it, cutoff, below, above):
    for p, marks in ((cutoff * .999, below), (cutoff * 1.001, above)):
        set_fit(it, 1.1254, p)
        it.dispatch(STORE)
        table = it.outreg_tables["item"]
        assert table.rows == (("Sample row", "1.125" + marks),)
        assert table.title == "outcome"
        assert table.note.split("; ") == ["* p<0.08", "** p<0.04", "*** p<0.02"]


@pytest.mark.parametrize(("p", "marks"), [(.08, ""), (.04, "*"), (.02, "**")])
def test_exact_threshold_uses_strict_inequality(it, monkeypatch, p, marks):
    monkeypatch.setattr(stats.t, "sf", lambda *_: p / 2)
    it.dispatch(STORE)
    assert it.outreg_tables["item"].rows[0][1] == "1.125" + marks


def test_append_copies_formatted_rows_and_replaces_names(it):
    it.dispatch(STORE)
    it.transcript.seek(0)
    it.transcript.truncate()
    it.dispatch(APPEND)
    pieces = it.transcript.getvalue().splitlines()
    assert pieces[0].startswith("warning:")
    assert "no table named item" in pieces[0]
    assert all("p<" not in piece for piece in pieces)
    first = it.outreg_tables["listing"]
    assert first.rows == (("Sample row", "1.125**"),)

    set_fit(it, -0.0002, .5)
    it.dispatch(STORE.replace("Sample row", "Second sample"))
    set_fit(it, 9.25, .012)
    it.transcript.seek(0)
    it.transcript.truncate()
    it.dispatch(APPEND)
    assert "warning:" not in it.transcript.getvalue()
    assert it.outreg_tables["item"].rows == (("Second sample", "-0.000"),)
    assert it.outreg_tables["listing"].rows == (*first.rows, ("Second sample", "-0.000"))
    assert first.rows == (("Sample row", "1.125**"),)


def test_rtf_replaces_existing_file_and_keeps_empty_note(it, tmp_path):
    it.dispatch(STORE.replace("Sample row", "Slate {A}"))
    it.dispatch(APPEND)
    target = tmp_path / "my results.doc"
    target.write_text("earlier output")
    it.e = {}
    it.dispatch(EXPORT)
    raw = target.read_text("ascii")
    assert raw.startswith(r"{\rtf1")
    assert r"\ql Slate \{A\}\cell" in raw
    assert r"\tab 1.125**\cell" in raw
    assert r"\qc Effect\cell" in raw
    assert r"\pard\qc \par" in raw
    assert len(re.findall(r"\\clbrdrt", raw)) == 4
    assert len(re.findall(r"\\clbrdrb", raw)) == 2
    assert "p<" not in raw


def test_file_failure_leaves_store_and_output_intact(it, tmp_path):
    it.dispatch(STORE)
    it.dispatch(APPEND)
    saved = it.outreg_tables.copy()
    target = tmp_path / "my results.doc"
    target.mkdir()
    (target / "existing").write_text("original")
    with pytest.raises(StataError) as exc:
        it.dispatch(EXPORT)
    assert exc.value.rc == 603
    assert it.outreg_tables == saved
    assert list(tmp_path.iterdir()) == [target]
    assert (target / "existing").read_text() == "original"


@pytest.mark.parametrize("call", [
    STORE.replace("keep(x)", "keep(x z)"),
    STORE.replace("keep(x)", "keep(none)"),
    STORE.replace("rtitle", "ctitles"),
    STORE.replace("rtitle", "rtitlex"),
    STORE.replace("stats(b)", "stats(se)"),
    STORE.replace("stats(b)", "stats(b t)"),
    STORE.replace("stats(b)", "stats(t)"),
    STORE.replace("starloc(1)", "starloc(2)"),
    STORE.replace("8 4 2", "2 4 8"),
    STORE.replace("8 4 2", "8 4"),
    STORE.replace("8 4 2", "8 four 2"),
    STORE.replace("noautosumm", "noautosumm(1)"),
    STORE.replace("store(item)", "store"),
    APPEND.replace("append", "merge"),
    APPEND.replace("append(item)", "append(absent)"),
    APPEND.replace('ctitles("", Effect)', 'ctitles("Group", Effect)'),
    APPEND.replace("Effect)", "Effect, Other)"),
    APPEND.replace('note("")', 'note("extra text")'),
    APPEND.replace(' note("")', ''),
    'outreg, replay(absent)',
    EXPORT.replace("listing", "absent"),
    EXPORT.replace("replace", "replace(1)"),
    EXPORT.replace(" replace", ""),
    EXPORT.replace("results.doc", "results.rtf"),
    EXPORT.replace("doc\"", 'doc" another.doc'),
    EXPORT + " nocenter",
    EXPORT + " plain",
    EXPORT + " multicol(1,1,2)",
    "frmttable, statmat(panel)",
])
def test_outside_forms_do_not_mutate(it, tmp_path, call):
    it.dispatch(STORE)
    it.dispatch(APPEND)
    before = it.outreg_tables.copy()
    dataset = it.ds
    it.transcript.seek(0)
    it.transcript.truncate()
    with pytest.raises(Unsupported):
        it.dispatch(call)
    assert it.outreg_tables == before
    assert it.ds is dataset
    assert it.transcript.getvalue() == ""
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("metadata", [{"cmd": "logit"}, {"vce": "ols"}, {"wtype": "pweight"}])
def test_other_estimation_results_refuse(it, metadata):
    it.e.update(metadata)
    with pytest.raises(Unsupported):
        it.dispatch(STORE)
    assert not hasattr(it, "outreg_tables")
