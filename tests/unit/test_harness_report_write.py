"""A report that cannot be written completely fails the run: no empty or cut-short file under a report's name."""
import errno
import json
import os
import sys
from pathlib import Path

import pytest

HARNESS = Path(__file__).resolve().parents[2] / "harness"
sys.path.insert(0, str(HARNESS))
import run as R  # noqa: E402

CASE = {"id": "c1", "source": {"doi": "doi:x"}, "dofile": "a.do", "files": [], "expected_log": {"file_id": 2}}


def fake_result(case, work):
    commands = [{"cmd": f". display {i}", "cls": "MATCH", "excluded": False} for i in range(40)]
    summary = {"commands": 40, "matched": 40, "matched_unwitnessed": 40, "matched_strict": 40,
               "with_output": 0, "with_output_matched": 0}
    return {"id": case["id"], "package": "doi:x", "status": "ok", "exit": 0, "seconds": 1.0, "stderr": "",
            "summary": summary, "commands": commands}


@pytest.fixture
def tree(tmp_path, monkeypatch):
    root = tmp_path / "tree"
    (root / "tests" / "cases" / "t").mkdir(parents=True)
    (root / "tests" / "cases" / "t" / "c1.json").write_text(json.dumps(CASE))
    monkeypatch.setattr(R, "ROOT", str(root))
    monkeypatch.setattr(R.C, "load", lambda f: dict(CASE))
    monkeypatch.setattr(R, "run_case", fake_result)
    monkeypatch.setattr(R.time, "strftime", lambda fmt: "2026-11-28")
    out = tmp_path / "out"
    out.mkdir()
    (out / "results.json").write_text('[{"id": "c1", "status": "ok"}]')  # an earlier run's report
    (out / "score.json").write_text('{"score": 1.0}')
    monkeypatch.setattr(sys, "argv", ["run.py", "--set", "t", "--out", str(out)])
    return out


class FullDisk:
    """The file a full disk gives: `write` stores what fits then raises ENOSPC, or the error waits for flush/close."""

    def __init__(self, f, at):
        self.f, self.at = f, at

    def write(self, s):
        if self.at == "write":
            self.f.write(s[: len(s) // 2])
            raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))
        return self.f.write(s)

    def flush(self):
        if self.at == "close":
            raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))
        self.f.flush()

    def fileno(self):
        return self.f.fileno()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.f.close()


def fail_one(monkeypatch, name, at):
    real_mkstemp, real_fdopen, made = R.tempfile.mkstemp, R.os.fdopen, {}

    def mkstemp(prefix="", suffix="", dir=None):
        fd, path = real_mkstemp(prefix=prefix, suffix=suffix, dir=dir)
        made[fd] = prefix
        return fd, path

    def fdopen(fd, *a, **k):
        f = real_fdopen(fd, *a, **k)
        return FullDisk(f, at) if made.get(fd) == f".{name}." else f

    monkeypatch.setattr(R.tempfile, "mkstemp", mkstemp)
    monkeypatch.setattr(R.os, "fdopen", fdopen)


def test_complete_reports_are_the_same_bytes_and_mode_as_before(tree, capsys):
    R.main()
    score = json.loads((tree / "score.json").read_text())
    assert score["matched"] == 40 and score["score"] == 1.0
    assert (tree / "results.json").read_text() == json.dumps([fake_result(CASE, None)], indent=1)
    assert (tree / "score.json").read_text() == json.dumps(score, indent=1)
    assert json.loads(capsys.readouterr().out) == score
    mask = os.umask(0)
    os.umask(mask)
    for name in ("results.json", "score.json"):
        assert (tree / name).stat().st_mode & 0o777 == 0o666 & ~mask
    assert sorted(os.listdir(tree)) == ["results.json", "score.json"]


@pytest.mark.parametrize("at", ["write", "close"])
@pytest.mark.parametrize("name", ["results.json", "score.json"])
def test_a_report_that_cannot_be_written_fails_the_run_and_leaves_no_report(tree, monkeypatch, capsys, name, at):
    fail_one(monkeypatch, name, at)
    with pytest.raises(SystemExit) as e:
        R.main()
    assert e.value.code == R.REPORT_NOT_WRITTEN != 0
    cap = capsys.readouterr()
    assert cap.out == ""  # no score printed for a run whose reports are not complete
    assert f"The score was not saved: could not write {name} in {tree}: [Errno 28] No space left on device" in cap.err
    assert "Neither results.json nor score.json was left there" in cap.err
    assert os.listdir(tree) == []  # neither report, no temporary, and the earlier run's reports are gone


def test_an_interrupted_write_leaves_no_report(tree, monkeypatch):
    real = R.json.dump

    def interrupted(data, f, **k):
        if isinstance(data, dict):
            raise KeyboardInterrupt
        real(data, f, **k)

    monkeypatch.setattr(R.json, "dump", interrupted)
    with pytest.raises(KeyboardInterrupt):
        R.main()
    assert os.listdir(tree) == []
