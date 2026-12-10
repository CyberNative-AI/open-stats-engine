"""Output framing, document writes, and open-package replays for asdoc logit and asdoc xtreg."""
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from test_logit import data
from test_xtreg import balanced_panel
from ose.dataset import Dataset, Variable
from ose.errors import StataError, Unsupported
from ose.missing import SYSMISS
from ose.interp import Interp

ROOT = Path(__file__).resolve().parents[2]
MODEL = "logit y x, nolog"


@pytest.fixture
def session(tmp_path):
    stream = io.StringIO()
    it = Interp(cwd=str(tmp_path), out=stream)
    it.ds = Dataset([Variable(name, "double", values) for name, values in data().items()])
    return it, stream


def test_output_and_model_match_unwrapped_logit(session, tmp_path):
    it, stream = session
    it.exec_line(MODEL)
    original = stream.getvalue()
    coefficients = it.e["_b"].copy()
    stream.truncate(0)
    stream.seek(0)

    script = tmp_path / "model.do"
    line = 'asdoc logit y x, nolog tzok nested save("field notes.doc")'
    script.write_text(line + "\n")
    it.run_file(script)
    assert stream.getvalue() == f". {line}\n{original}  tzok\nClick to Open File:  field notes.doc\n\n. \n"
    assert list(it.e["_b"]) == list(coefficients)
    document = (tmp_path / "field notes.doc").read_bytes()
    assert document.startswith(b"{\\rtf1")
    assert b"\\fmodern Courier New" in document
    assert b"Logistic regression" in document
    assert document.endswith(b"}\n")


def test_append_reset_and_replace(session, tmp_path):
    it, stream = session
    path = tmp_path / "Myfile.doc"
    it.exec_line(f"asdoc {MODEL} nested dec(3) setstars(**@0.01, *@0.05) fs(10) font(CMU Serif) stat(ll chi2 p)")
    assert "already exists" not in stream.getvalue()
    it.exec_line(f"asdoc {MODEL} append")
    assert "already exists" not in stream.getvalue()
    it.exec_line(f"asdoc {MODEL} reset")
    assert stream.getvalue().count("already exists") == 1
    assert path.read_bytes().count(b"Logistic regression") == 3
    it.exec_line(f"asdoc {MODEL} replace")
    assert stream.getvalue().count("already exists") == 1
    assert path.read_bytes().count(b"Logistic regression") == 1


def test_quiet_run_saves_but_keeps_active_log_silent(session, tmp_path):
    it, stream = session
    it.exec_line("log using session.log, text")
    it.exec_line(f"quietly asdoc {MODEL}")
    assert "Logistic regression" not in stream.getvalue()
    assert (tmp_path / "Myfile.doc").exists()
    it.exec_line(f"asdoc {MODEL} append")
    it.exec_line("log close")
    active_log = (tmp_path / "session.log").read_text()
    assert active_log.count("Logistic regression") == 1
    assert active_log.count("Click to Open File:") == 1


@pytest.mark.parametrize("line", [
    "asdoc summarize x",
    f"asdoc {MODEL} otheroption",
    f"asdoc {MODEL} save",
    f"asdoc {MODEL} tzok(1)",
    f"asdoc {MODEL} append replace",
    f"asdoc {MODEL} save(../outside.doc)",
    f"asdoc {MODEL} save(link/result.doc)",
])
def test_unsupported_forms_leave_files_untouched(session, tmp_path, line):
    it, _ = session
    outside = tmp_path.parent / (tmp_path.name + "-neighbor")
    outside.mkdir()
    (tmp_path / "link").symlink_to(outside, target_is_directory=True)
    with pytest.raises(Unsupported):
        it.exec_line(line)
    assert list(tmp_path.iterdir()) == [tmp_path / "link"]
    assert list(outside.iterdir()) == []


def test_existing_foreign_document_requires_explicit_replace(session, tmp_path):
    it, _ = session
    path = tmp_path / "Myfile.doc"
    path.write_bytes(b"other document")
    with pytest.raises(Unsupported):
        it.exec_line(f"asdoc {MODEL} append")
    assert path.read_bytes() == b"other document"
    it.exec_line(f"asdoc {MODEL} replace")
    assert path.read_bytes().startswith(b"{\\rtf1")


def test_fit_and_write_failures_do_not_publish_a_new_model(session, tmp_path, monkeypatch):
    it, stream = session
    it.exec_line(f"asdoc {MODEL}")
    path = tmp_path / "Myfile.doc"
    original = path.read_bytes()
    estimates = it.e
    transcript = stream.getvalue()
    with pytest.raises(StataError, match="not found"):
        it.exec_line("asdoc logit y absent, append")

    def fail_replace(source, target):
        raise OSError("storage unavailable")

    monkeypatch.setattr("ose.commands.asdoc.os.replace", fail_replace)
    with pytest.raises(StataError, match="cannot write"):
        it.exec_line(f"asdoc {MODEL} append")
    assert it.e is estimates
    assert stream.getvalue() == transcript
    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]


def _pinned_replay_inputs(case):
    cache = Path(os.environ.get("OSE_CACHE", Path.home() / ".cache/open-stats-engine")) / "dataverse"
    paths = []
    for entry in [*case["files"], case["expected_log"]]:
        suffix = ".orig" if entry.get("original") else ""
        path = cache / f'{entry["file_id"]}{suffix}'
        if path.is_file():
            assert hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"]
        paths.append(path)
    if not all(path.is_file() for path in paths):
        pytest.skip("open package files are not cached")
    return paths


def test_open_asdoc_replay(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "harness"))
    from logmatch import match_logs
    from run import log_linesize

    path = ROOT / "tests/cases/open/dv-AIZHJO-under-god-replication-codes.json"
    case = json.loads(path.read_text())
    dataset, dofile, log = _pinned_replay_inputs(case)
    expected = log.read_text()
    script = tmp_path / "run.do"
    script.write_bytes(f'quietly use "{dataset}", clear\n'.encode() + dofile.read_bytes())
    transcript = tmp_path / "run.log"
    proc = subprocess.run(
        [sys.executable, "-s", "-m", "ose", "run", str(script), "--cwd", str(tmp_path),
         "--transcript", str(transcript), "--linesize", str(log_linesize(expected))],
        env={**os.environ, "PYTHONPATH": str(ROOT / "engine")}, capture_output=True, text=True,
        timeout=60,
    )
    assert proc.returncode == 2
    assert "fitted probability is within 1e-5 of 0 or 1" in proc.stderr
    actual = transcript.read_text()
    note = next(line for line in expected.splitlines(keepends=True) if line.startswith("(File "))
    assert note not in actual
    rows = match_logs(expected.replace(note, "", 1), actual, exit_code=proc.returncode)
    wrapped = [row for row in rows if row["cmd"].startswith("asdoc logit ")]
    assert [row["cls"] for row in wrapped[:4]] == ["MATCH", "MATCH", "MATCH", "UNSUPPORTED"]
    assert [row["approx"] for row in wrapped[:3]] == [0, 0, 0]
    assert all(row["cls"] == "NOT_RUN" for row in wrapped[4:])
    assert actual.count("  tzok\nClick to Open File:  Myfile.doc\n\n") == 3
    assert (tmp_path / "Myfile.doc").read_bytes().count(b"Logistic regression") == 3


PANEL_MODEL = "xtreg y x z, robust"


def panel_session(tmp_path, missing_ids=3):
    stream = io.StringIO()
    it = Interp(cwd=str(tmp_path), out=stream)
    values = balanced_panel()
    values["g"] = values["g"].copy()
    values["g"][:missing_ids] = SYSMISS
    it.ds = Dataset([Variable(name, "double", column) for name, column in values.items()])
    it.exec_line("xtset g t")
    stream.truncate(0)
    stream.seek(0)
    return it, stream


def test_xtreg_output_is_the_unwrapped_fit_after_the_generated_note(tmp_path):
    it, stream = panel_session(tmp_path)
    it.exec_line(PANEL_MODEL)
    original = stream.getvalue()
    coefficients, covariance = it.e["_b"].copy(), it.e["V"].copy()
    stream.truncate(0)
    stream.seek(0)
    it.exec_line(f"asdoc {PANEL_MODEL} nested dec(3) tzok setstars(***@0.001, **@0.01, *@0.05) fs(10) "
                 "font(CMU Serif) stat(ll chi2 p) reset")
    assert stream.getvalue() == f"(3 missing values generated)\n{original}  tzok\nClick to Open File:  Myfile.doc\n"
    assert it.e["vce"] == "cluster" and it.e["clustvar"] == "g"
    assert np.array_equal(it.e["_b"], coefficients) and np.array_equal(it.e["V"], covariance)
    assert (tmp_path / "Myfile.doc").read_bytes().count(b"Random-effects GLS regression") == 1


@pytest.mark.parametrize("missing_ids,note", [(1, "(1 missing value generated)\n"), (0, "")])
def test_generated_note_counts_missing_panel_ids(tmp_path, missing_ids, note):
    it, stream = panel_session(tmp_path, missing_ids)
    it.exec_line(f"asdoc {PANEL_MODEL} nested dec(3)")
    assert stream.getvalue().startswith(note + "\nRandom-effects GLS regression")


def test_notice_follows_option_spacing(tmp_path):
    it, stream = panel_session(tmp_path)
    notice = "(File Myfile.doc already exists, option append was assumed)"
    steps = [
        ("nested dec(3) reset", False),      # new file: no notice
        ("nested dec(3) reset", True),       # existing file, no append token
        ("nested dec(3) append", False),     # whitespace before append
        ("nested dec(3) title(T) keep(x z _cons)append", True),   # `)append`: appends, notice still printed
        ("nested dec(3) title(T) keep(x z _cons) append", False),
    ]
    for options, expected in steps:
        stream.truncate(0)
        stream.seek(0)
        it.exec_line(f"asdoc {PANEL_MODEL} {options}")
        lines = stream.getvalue().splitlines()
        assert (lines[0] == notice) is expected, options
        assert lines[1 if expected else 0] == "(3 missing values generated)"
    assert (tmp_path / "Myfile.doc").read_bytes().count(b"Random-effects GLS regression") == len(steps)


@pytest.mark.parametrize("line", [
    f"asdoc {PANEL_MODEL} title(T)append",
    f"asdoc {PANEL_MODEL} stat(ll chi2 p)append",
    f"asdoc {PANEL_MODEL} keep(x)replace",
    f"asdoc {PANEL_MODEL} append keep(x)append",
    f"asdoc {PANEL_MODEL} otheroption",
    "asdoc xtreg y x z, robust fe",
    "asdoc xtreg y x z, vce(cluster t)",
    "asdoc regress y x z",
])
def test_unpinned_xtreg_forms_refuse_and_leave_no_file(tmp_path, line):
    it, _ = panel_session(tmp_path)
    with pytest.raises(Unsupported):
        it.exec_line(line)
    assert list(tmp_path.iterdir()) == []


def test_logit_keeps_refusing_an_adjacent_append(session, tmp_path):
    it, _ = session
    with pytest.raises(Unsupported):
        it.exec_line(f"asdoc {MODEL} title(T) keep(x)append")
    assert list(tmp_path.iterdir()) == []


def _block(text, start):
    """The text from the line starting `start` to the next command echo that is not a blank one."""
    lines = text.splitlines(keepends=True)
    first = max(i for i, line in enumerate(lines) if line.startswith(start))
    end = next((i for i in range(first + 1, len(lines))
                if lines[i].startswith(". ") and lines[i].strip() != "."), len(lines))
    return "".join(lines[first:end])


def test_open_asdoc_xtreg_replay(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "harness"))
    from logmatch import match_logs
    from run import log_linesize

    path = ROOT / "tests/cases/open/dv-HWMZII-with-friends-like-these.json"
    case = json.loads(path.read_text())
    dataset, dofile, log = _pinned_replay_inputs(case)
    expected = log.read_text()
    script = tmp_path / "run.do"
    script.write_bytes(f'quietly use "{dataset}", clear\n'.encode() + dofile.read_bytes())
    transcript = tmp_path / "run.log"
    proc = subprocess.run(
        [sys.executable, "-s", "-m", "ose", "run", str(script), "--cwd", str(tmp_path),
         "--transcript", str(transcript), "--linesize", str(log_linesize(expected))],
        env={**os.environ, "PYTHONPATH": str(ROOT / "engine")}, capture_output=True, text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    actual = transcript.read_text()
    # The author's Myfile.doc existed before the first block; a fresh directory has none.
    note = next(line for line in expected.splitlines(keepends=True) if line.startswith("(File "))
    assert actual.count(note) == expected.count(note) - 1 == 5
    rows = match_logs(expected.replace(note, "", 1), actual, exit_code=proc.returncode)
    wrapped = [row for row in rows if row["cmd"].startswith("asdoc xtreg ")]
    assert len(wrapped) == 12
    assert [row["cls"] for row in wrapped[:11]] == ["MATCH"] * 11
    assert [row["approx"] for row in wrapped[:11]] == [0] * 11
    # The last block is scored on its own: across the whole log the matcher pairs the transcript's closing blank
    # echo with one of the three blank echoes before it in the author's log, which leaves the block unpaired.
    last = [line for line in expected.splitlines() if line.startswith(". asdoc xtreg ")][-1]
    [row] = match_logs(_block(expected, last), _block(actual, last), exit_code=0,
                       dofile_text=dofile.read_text(errors="replace"))
    assert row["cls"] == "MATCH" and row["approx"] == 0
    assert actual.count("(10 missing values generated)\n") == 12
    assert (tmp_path / "Myfile.doc").read_bytes().count(b"Random-effects GLS regression") == 12
