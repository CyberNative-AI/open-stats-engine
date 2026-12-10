"""A case whose input cannot be fetched is reported by case and file ID; the set still writes its report."""
import hashlib
import http.client
import json
import os
import sys
import urllib.error
from pathlib import Path

import pytest

HARNESS = Path(__file__).resolve().parents[2] / "harness"
sys.path.insert(0, str(HARNESS))
import cases as C  # noqa: E402
import run as R  # noqa: E402


def no_network(*a, **k):
    raise urllib.error.URLError("[Errno -3] Temporary failure in name resolution")


def cut_off(*a, **k):
    raise http.client.IncompleteRead(b"partial")


@pytest.mark.parametrize("failure", [no_network, cut_off])
def test_failed_download_names_the_file_and_leaves_no_part(tmp_path, monkeypatch, failure):
    monkeypatch.setattr(C, "CACHE", str(tmp_path))
    monkeypatch.setattr(C.urllib.request, "urlopen", failure)
    with pytest.raises(C.FetchError) as e:
        C.fetch({"file_id": 14443903, "path": "02_analysis/x.do"})
    assert e.value.file_id == 14443903
    assert str(e.value).startswith("Dataverse file 14443903 (02_analysis/x.do): not in cache")
    assert os.listdir(tmp_path / "dataverse") == []


def test_sha256_mismatch_is_a_fetch_error(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "CACHE", str(tmp_path))
    (tmp_path / "dataverse").mkdir()
    (tmp_path / "dataverse" / "7").write_bytes(b"changed")
    with pytest.raises(C.FetchError, match="sha256 mismatch for file 7"):
        C.fetch({"file_id": 7, "sha256": hashlib.sha256(b"original").hexdigest()})
    assert issubclass(C.FetchError, RuntimeError)  # callers that caught the old RuntimeError still do


def test_missing_expected_log_is_named(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "CACHE", str(tmp_path))
    monkeypatch.setattr(C.urllib.request, "urlopen", no_network)
    with pytest.raises(C.FetchError, match=r"Dataverse file 9 \(the authors' log\)"):
        C.expected_text({"expected_log": {"file_id": 9}})


def test_run_case_records_fetch_failure_and_drops_old_transcript(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(C.urllib.request, "urlopen", no_network)
    work = tmp_path / "work"
    work.mkdir()
    old = work / "c1.transcript.log"
    old.write_text("an earlier run's transcript")
    case = {"id": "c1", "source": {"doi": "doi:x"}, "dofile": "a.do",
            "files": [{"file_id": 14443903, "path": "a.do"}], "expected_log": {"file_id": 2}}
    r = R.run_case(case, str(work))
    assert r["status"] == "fetch_failed" and r["exit"] is None and r["commands"] == []
    assert r["stderr"].startswith("input not fetched: Dataverse file 14443903 (a.do): not in cache")
    assert r["summary"]["commands"] == 0 and r["summary"]["matched"] == 0
    assert not old.exists()


def test_set_with_a_failed_fetch_writes_its_report_and_exits_1(tmp_path, monkeypatch, capsys):
    """Relative --out, an old report in it, one case that cannot fetch: the report is this run's, exit 1."""
    root = tmp_path / "tree"
    (root / "tests" / "cases" / "t").mkdir(parents=True)
    case = {"id": "c1", "source": {"doi": "doi:x"}, "dofile": "a.do",
            "files": [{"file_id": 14443903, "path": "a.do"}], "expected_log": {"file_id": 2}}
    (root / "tests" / "cases" / "t" / "c1.json").write_text(json.dumps(case))
    monkeypatch.setattr(R, "ROOT", str(root))
    monkeypatch.setattr(C, "CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(C.urllib.request, "urlopen", no_network)
    caller = tmp_path / "caller"
    out = caller / "rel-out"
    out.mkdir(parents=True)
    (out / "results.json").write_text('[{"id": "c1", "status": "ok"}]')
    (out / "score.json").write_text("{}")
    monkeypatch.chdir(caller)
    monkeypatch.setattr(sys, "argv", ["run.py", "--set", "t", "--out", "rel-out"])
    with pytest.raises(SystemExit) as e:
        R.main()
    assert e.value.code == 1
    [r] = json.loads((out / "results.json").read_text())
    assert r["id"] == "c1" and r["status"] == "fetch_failed" and "Dataverse file 14443903" in r["stderr"]
    score = json.loads((out / "score.json").read_text())
    assert score["fetch_failed"] == ["c1"] and score["cases"] == 0 and score["score"] is None
    assert "c1: input not fetched: Dataverse file 14443903 (a.do)" in capsys.readouterr().err
    assert (out / "work").is_dir()  # the relative folder was resolved against the caller's cwd


def test_unknown_case_with_a_relative_out_creates_nothing_and_keeps_exit_2(tmp_path, monkeypatch, capsys):
    """The unknown-case refusal comes before anything the report code writes or removes."""
    root = tmp_path / "tree"
    (root / "tests" / "cases" / "t").mkdir(parents=True)
    (root / "tests" / "cases" / "t" / "c1.json").write_text(json.dumps(
        {"id": "c1", "source": {"doi": "doi:x"}, "dofile": "a.do", "files": [], "expected_log": {"file_id": 2}}))
    monkeypatch.setattr(R, "ROOT", str(root))
    caller = tmp_path / "caller"
    caller.mkdir()
    monkeypatch.chdir(caller)
    monkeypatch.setattr(sys, "argv", ["run.py", "--set", "t", "--case", "c1_typo", "--out", "rel-out"])
    with pytest.raises(SystemExit) as e:
        R.main()
    assert e.value.code == 2
    cap = capsys.readouterr()
    assert "unknown case ID 'c1_typo' for --set 't'" in cap.err and cap.out == ""
    assert os.listdir(caller) == []
