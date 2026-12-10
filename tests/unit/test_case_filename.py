"""A source filename can be recovered without publishing the author's filename."""
import hashlib
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "harness"))
import cases


def digest(content):
    return hashlib.sha256(content).hexdigest()


def setup_case(tmp_path, monkeypatch, token="station_fixture.csv", repeat=False):
    cache = tmp_path / "cache"
    monkeypatch.setattr(cases, "CACHE", str(cache))
    folder = cache / "dataverse"
    folder.mkdir(parents=True)
    payload = b"value\nfruit\n"
    program = f"read {token}{' ' + token if repeat else ''}\n".encode()
    (folder / "1").write_bytes(payload)
    (folder / "2").write_bytes(program)
    entry = {"file_id": 1, "sha256": digest(payload),
             "filename_from_dofile": {"line": 1, "sha256": digest(token.encode())}}
    script = {"file_id": 2, "sha256": digest(program), "path": "reader.do"}
    return {"files": [entry, script], "dofile": "reader.do"}


def test_builds_original_layout(tmp_path, monkeypatch):
    case = setup_case(tmp_path, monkeypatch)
    root = tmp_path / "out"
    cases.workspace(case, root)
    assert (root / "station_fixture.csv").read_bytes() == b"value\nfruit\n"
    assert (root / "reader.do").is_file()


@pytest.mark.parametrize("token", ["../outside", "/external", "folder/file", r"folder\file", ".."])
def test_unsafe_basename_refused(tmp_path, monkeypatch, token):
    case = setup_case(tmp_path, monkeypatch, token)
    with pytest.raises(ValueError, match="safe matching basename"):
        cases.workspace(case, tmp_path / "out")


def test_ambiguous_basename_refused(tmp_path, monkeypatch):
    case = setup_case(tmp_path, monkeypatch, repeat=True)
    with pytest.raises(ValueError, match="safe matching basename"):
        cases.workspace(case, tmp_path / "out")


@pytest.mark.parametrize("failure", ["source", "payload", "name", "line", "explicit"])
def test_broken_reference_refused(tmp_path, monkeypatch, failure):
    case = setup_case(tmp_path, monkeypatch)
    entry, script = case["files"]
    if failure == "source":
        script["sha256"] = digest(b"wrong program")
    elif failure == "payload":
        entry["sha256"] = digest(b"wrong payload")
    elif failure == "name":
        entry["filename_from_dofile"]["sha256"] = digest(b"other")
    elif failure == "line":
        entry["filename_from_dofile"]["line"] = 2
    else:
        entry["path"] = "untrusted"
    with pytest.raises((ValueError, RuntimeError)):
        cases.workspace(case, tmp_path / "out")
