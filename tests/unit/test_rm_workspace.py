"""Tests for `rm`: removal of a file the do-file itself saved, inside the case workspace.

Witness: open case dv-G1UYL0-build_data, do-file lines 17/26/39 (save), 70/75/247 (last reads),
the three lines after them (rm);
original log lines 60-61, 74-75, 109-110 (saved), 138/164/794 (read), 810/812/814 (rm, no output lines).
Every name below is invented. Nothing outside tmp_path is touched.

Tests marked WITNESSED follow the log. Tests marked POLICY are our proposal where no open log decides:
the engine should refuse (exit 1 or Unsupported), not guess.

The tests after the missing-file tests cover `erase`, capture,
directories, wildcards, links and engine tempfiles.
"""
import os
from pathlib import Path
import subprocess
import sys

import pytest

ENGINE = Path(__file__).resolve().parents[2] / "engine"

PRELUDE = """\
clear
set obs 5
generate id = _n
generate x = id * 10
sort id
save keep_a, replace
save keep_b, replace
save gone_a, replace
save gone_b, replace
"""


def run(tmp_path, source):
    dofile = tmp_path / "case.do"
    transcript = tmp_path / "case.log"
    dofile.write_text(source)
    p = subprocess.run(
        [sys.executable, "-m", "ose", "run", str(dofile), "--cwd", str(tmp_path), "--transcript", str(transcript)],
        env=dict(os.environ, PYTHONPATH=str(ENGINE), TMPDIR=str(tmp_path)),
        capture_output=True, text=True, check=False,
    )
    return p.returncode, (transcript.read_text() if transcript.exists() else ""), p


def lines(log):
    return log.split("\n")


def after(log, command):
    """The lines after an echoed command, up to the next echoed command."""
    out = lines(log)
    i = next(n for n, line in enumerate(out) if line == f". {command}")
    j = next((n for n in range(i + 1, len(out)) if out[n].startswith(". ")), len(out))
    return out[i + 1:j]


def test_witnessed_rm_removes_saved_file_and_prints_nothing(tmp_path):
    """WITNESSED: build_data log 810-815. `rm tmp.dta` after `save tmp, replace`: file gone, no output line."""
    outside = tmp_path.parent / (tmp_path.name + "_outside")
    outside.mkdir()
    (outside / "gone_a.dta").write_bytes(b"sentinel")  # same base name, other directory
    rc, log, p = run(tmp_path, PRELUDE + "rm gone_a.dta\nrm gone_b.dta\nsummarize x\n")
    assert rc == 0, p.stderr
    assert not (tmp_path / "gone_a.dta").exists()
    assert not (tmp_path / "gone_b.dta").exists()
    assert (tmp_path / "keep_a.dta").exists() and (tmp_path / "keep_b.dta").exists()
    assert (outside / "gone_a.dta").read_bytes() == b"sentinel"
    assert [x for x in after(log, "rm gone_a.dta") if x.strip()] == []
    assert [x for x in after(log, "rm gone_b.dta") if x.strip()] == []


def test_witnessed_rm_leaves_data_in_memory_alone(tmp_path):
    """WITNESSED: build_data log 821-836. The dependent commands after the three rm lines act on memory
    (a `drop if` and a replacing `save`), never on the removed files."""
    rc, log, p = run(tmp_path, PRELUDE + "rm gone_a.dta\ndrop if id > 3\nsave built, replace\n")
    assert rc == 0, p.stderr
    assert "(2 observations deleted)" in log
    assert "file built.dta saved" in log
    assert (tmp_path / "built.dta").exists()


def test_witnessed_rm_after_last_read(tmp_path):
    """WITNESSED: files are read by merge/using first, removed afterwards (do 75 -> 250, 247 -> 251)."""
    src = PRELUDE + "preserve\nkeep id\nsave side, replace\nrestore\nmerge 1:1 id using side\nrm side.dta\ntab _merge\n"
    rc, log, p = run(tmp_path, src)
    assert rc == 0, p.stderr
    assert not (tmp_path / "side.dta").exists()


def test_weak_capture_rm_sets_rc_zero_on_existing_file(tmp_path):
    """WEAKER (ALS5GH replication log 199-218): a captured `rm` of a text file was followed by the `_rc==0` branch.
    The log does not show that the file existed, so this is the existing-file case only."""
    rc, log, p = run(tmp_path, PRELUDE + "capture rm gone_a.dta\ndisplay _rc\n")
    assert rc == 0, p.stderr
    assert "\n0\n" in log


def test_witnessed_missing_file_prints_nothing_and_run_continues(tmp_path):
    """WITNESSED (open package 93GQFW, Ch5 log 874 and 2227): the same literal name is erased twice in one run,
    and nothing between the two lines writes that name (every export in between names its own file in another
    folder). So at least one of the two removed a file that was not there. Both print nothing and the run goes
    on to `log close`. An uncaptured error would have stopped the do-file, so the return code is 0."""
    assert not (tmp_path / "never_made.pdf").exists()
    rc, log, p = run(tmp_path, PRELUDE + "rm never_made.pdf\nsummarize x\nerase never_made.pdf\nsummarize id\n")
    assert rc == 0, p.stderr
    assert [x for x in after(log, "rm never_made.pdf") if x.strip()] == []
    assert [x for x in after(log, "erase never_made.pdf") if x.strip()] == []
    assert "Obs" in log  # the commands after each erase ran
    assert "never_made.pdf was not there" in p.stderr  # a note for the user, outside the log
    assert all((tmp_path / f).exists() for f in ("keep_a.dta", "keep_b.dta", "gone_a.dta", "gone_b.dta"))


def test_witnessed_missing_then_loop_then_saved_file(tmp_path):
    """WITNESSED shape (Ch4 log of the same package): a missing-file erase, then a loop of quiet erases, then the
    end. The loop names here were never saved; the log does not say whether the author's were."""
    src = PRELUDE + "erase never_made.pdf\nforval i=1(1)2 {\n    qui erase piece`i'.gph\n}\nerase gone_a.dta\nsummarize x\n"
    rc, log, p = run(tmp_path, src)
    assert rc == 0, p.stderr
    assert not (tmp_path / "gone_a.dta").exists()
    assert "Obs" in log


def test_policy_rm_stays_in_workspace(tmp_path):
    """POLICY: a path that leaves the case workspace is refused before any filesystem call."""
    victim = tmp_path.parent / (tmp_path.name + "_victim.dta")
    victim.write_bytes(b"sentinel")
    rc, log, p = run(tmp_path, PRELUDE + f"rm {victim}\n")
    assert rc != 0
    assert "not implemented: command rm" not in p.stderr
    assert "outside the run's folder" in p.stderr
    assert victim.read_bytes() == b"sentinel"


# `erase` is the publisher-documented name of the same command.

def test_erase_spelling_removes_like_rm(tmp_path):
    rc, log, p = run(tmp_path, PRELUDE + "erase gone_a.dta\nerase \"gone_b.dta\"\n")
    assert rc == 0, p.stderr
    assert not (tmp_path / "gone_a.dta").exists() and not (tmp_path / "gone_b.dta").exists()
    assert [x for x in after(log, "erase gone_a.dta") if x.strip()] == []


def test_capture_of_a_missing_file_sets_rc_zero(tmp_path):
    """Follows from the witness above: the uncaptured form returns 0, and capture does not change what a
    command returns, so `_rc` is 0 too."""
    rc, log, p = run(tmp_path, PRELUDE + "capture rm no_such_file.dta\ndisplay _rc\n")
    assert rc == 0, p.stderr
    assert "\n0\n" in log


def test_rm_in_subfolder_of_the_run_folder(tmp_path):
    (tmp_path / "sub").mkdir()
    rc, log, p = run(tmp_path, PRELUDE + "save sub/side, replace\nrm sub/side.dta\n")
    assert rc == 0, p.stderr
    assert not (tmp_path / "sub" / "side.dta").exists()


@pytest.mark.parametrize("line, words", [
    ("rm sub", "directory"),
    ("rm gone_*.dta", "wildcard"),
    ("rm ../escape/gone_a.dta", "outside"),
    ("rm link.dta", "outside"),
])
def test_unwitnessed_forms_refuse_and_touch_nothing(tmp_path, line, words):
    (tmp_path / "sub").mkdir()
    escape = tmp_path.parent / "escape"
    escape.mkdir(exist_ok=True)
    (escape / "gone_a.dta").write_bytes(b"sentinel")
    other = tmp_path.parent / (tmp_path.name + "_linked.dta")
    other.write_bytes(b"sentinel")
    (tmp_path / "link.dta").symlink_to(other)
    rc, log, p = run(tmp_path, PRELUDE + line + "\n")
    assert rc != 0
    assert words in p.stderr
    assert (tmp_path / "sub").is_dir()
    assert (tmp_path / "gone_a.dta").exists() and (tmp_path / "gone_b.dta").exists()
    assert (escape / "gone_a.dta").read_bytes() == b"sentinel"
    assert other.read_bytes() == b"sentinel"


def test_engine_tempfile_may_be_erased(tmp_path):
    """A name handed out by `tempfile` belongs to the run even though it lives in the temporary folder."""
    rc, log, p = run(tmp_path, PRELUDE + "tempfile t\nsave `t'\nerase `t'\nsummarize x\n")
    assert rc == 0, p.stderr
    assert "Obs" in log
