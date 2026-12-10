"""A deposited file the do-file overwrites is staged as a writable copy; the cache keeps its bytes and mode.

Invented datasets and file names only. A deposit is a dataset in the archive's cache; the case stages it into a
fresh workspace. Each test records the cache file's bytes and mode before staging and checks them after the replay.
"""
import hashlib
import io
import os
import stat
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "harness"))
sys.path.insert(0, str(ROOT / "engine"))

import cases  # noqa: E402
from ose import commands  # noqa: E402,F401
from ose.interp import Interp  # noqa: E402


def dta(tmp_path, values):
    """An invented one-variable dataset, written by the engine in a scratch folder."""
    scratch = tmp_path / ("make-" + "-".join(map(str, values)))
    scratch.mkdir()
    it = Interp(cwd=str(scratch), out=io.StringIO())
    for line in ("clear", f"set obs {len(values)}", "gen double v = .",
                 *(f"replace v = {x} in {i}" for i, x in enumerate(values, 1)), 'save "made.dta"'):
        it.exec_line(line)
    return (scratch / "made.dta").read_bytes()


def deposit(tmp_path, monkeypatch, dofile, data, extra_do=None, modes=None):
    """Cache the do-file and the deposits (mode 0600, as fetch leaves them, unless `modes` names another), return
    (case, cache paths)."""
    cache = tmp_path / "cache" / "dataverse"
    cache.mkdir(parents=True)
    monkeypatch.setattr(cases, "CACHE", str(tmp_path / "cache"))
    files, paths = [], {}
    items = [("main.do", dofile.encode())] + list((extra_do or {}).items()) + list(data.items())
    for fid, (name, payload) in enumerate(items, 1):
        p = cache / str(fid)
        p.write_bytes(payload if isinstance(payload, bytes) else payload.encode())
        os.chmod(p, (modes or {}).get(name, 0o600))
        files.append({"path": name, "file_id": fid, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()})
        paths[name] = p
    return {"id": "c1", "source": {"doi": "doi:x"}, "dofile": "main.do", "files": files}, paths


def state(p):
    s = os.stat(p)
    return hashlib.sha256(Path(p).read_bytes()).hexdigest(), stat.S_IMODE(s.st_mode), s.st_ino


def replay(root):
    out = io.StringIO()
    Interp(cwd=str(root), out=out).run_file(str(root / "main.do"))
    return out.getvalue()


def mean_line(transcript):
    return next(line for line in transcript.splitlines() if line.lstrip().startswith("v |")).split()


def test_write_before_read_replays_its_own_output_and_keeps_the_deposit(tmp_path, monkeypatch):
    authors = dta(tmp_path, [7, 8, 9])
    do = 'clear\nset obs 3\ngen double v = _n\nsave "out.dta", replace\nuse "out.dta", clear\nsummarize v\n'
    case, cache = deposit(tmp_path, monkeypatch, do, {"out.dta": authors})
    before = state(cache["out.dta"])
    assert cases.write_plan(case) == {"out.dta": "write-before-read"}
    root = Path(cases.workspace(case, tmp_path / "ws"))
    staged = root / "out.dta"
    assert staged.read_bytes() == authors                    # present, as in the authors' run
    assert os.stat(staged).st_ino != before[2] and os.access(staged, os.W_OK)
    printed = replay(root)
    assert "file out.dta saved" in printed and "not found" not in printed
    assert mean_line(printed)[2:5] == ["3", "2", "1"]        # the later read sees the replay's 1..3, not 7..9
    assert hashlib.sha256(staged.read_bytes()).hexdigest() != before[0]
    assert state(cache["out.dta"]) == before                 # cache bytes, mode 0600 and inode unchanged
    assert os.stat(cache["out.dta"]).st_nlink == 1


def test_read_before_write_reads_the_deposit_then_replaces_the_workspace_copy(tmp_path, monkeypatch):
    authors = dta(tmp_path, [1, 2, 3])
    do = ('use "in.dta", clear\nreplace v = v * 10\nsave "in.dta", replace\n'
          'use "in.dta", clear\nsummarize v\n')
    case, cache = deposit(tmp_path, monkeypatch, do, {"in.dta": authors})
    before = state(cache["in.dta"])
    assert cases.write_plan(case) == {"in.dta": "read-before-write"}
    root = Path(cases.workspace(case, tmp_path / "ws"))
    printed = replay(root)
    assert mean_line(printed)[2:5] == ["3", "20", "10"]      # the deposit was the input
    assert hashlib.sha256((root / "in.dta").read_bytes()).hexdigest() != before[0]
    assert state(cache["in.dta"]) == before


def test_a_bare_save_writes_the_dataset_last_used(tmp_path, monkeypatch):
    case, cache = deposit(tmp_path, monkeypatch, 'use "in.dta", clear\nsave, replace\n',
                          {"in.dta": dta(tmp_path, [1, 2])})
    assert cases.write_plan(case) == {"in.dta": "read-before-write"}


@pytest.mark.parametrize("do, order", [
    ('#delimit ;\nuse "in.dta", clear; save "in.dta", replace;\n', "read-before-write"),
    ('#delimit ;\nclear; set obs 1; gen v = 1; save "in.dta", replace; use "in.dta", clear;\n', "write-before-read"),
    ('clear\nset obs 1\ngen v = 1\nsave in, replace\n', "write-only"),
    # a read inside a one-line if/else after an unconditional save, and before a save
    ('clear\nset obs 1\ngen v = 1\nsave in, replace\nif 1 use in, clear\n', "write-before-read"),
    ('if 1 use in, clear\nsave in, replace\n', "read-before-write"),
    ('if 1 use in, clear\nif 1 save in, replace\n', "read-before-write"),
    ('if 1 use in, clear\nuse in, clear\nif 1 save in, replace\nuse in, clear\n', "read-before-write"),
])
def test_statement_order_on_one_line_and_names_without_extension(tmp_path, monkeypatch, do, order):
    case, _ = deposit(tmp_path, monkeypatch, do, {"in.dta": dta(tmp_path, [1])})
    assert cases.write_plan(case) == {"in.dta": order}


@pytest.mark.parametrize("do, extra, lines", [
    # a loop: the second pass reads what the first pass wrote
    ('foreach k in 1 2 {\n  use "in.dta", clear\n  save "in.dta", replace\n}\n', None, [2, 3]),
    # a capture'd save first: if it fails, the read sees the authors' deposit
    ('clear\nset obs 1\ngen v = 1\ncapture save "in.dta", replace\nuse "in.dta", clear\n', None, [4, 5]),
    # a one-line if can skip the save, so the later read might see the deposit
    ('set obs 2\ngen v = 1\nif v[1] == 1 save "in.dta", replace\nuse "in.dta", clear\n',
     None, [3, 4]),
    # the same with the read also in a one-line if, the name without its extension
    ('set obs 2\ngen v = 2\nif v[1] == 0 save in, replace\nif 1 use in, clear\n', None, [3, 4]),
    # ... and in a one-line else
    ('set obs 2\ngen v = 2\nif v[1] == 0 save in, replace\nif v[1] == 0 display "x"\nelse use in, clear\n',
     None, [3, 5]),
    # A guarded read cannot establish the deposit as an input for an unconditional read after a guarded save.
    ('set obs 2\ngen v = 2\nif v[1] == 0 use in, clear\nif v[1] == 3 save in, replace\nuse in, clear\n',
     None, [3, 4, 5]),
    ('set obs 2\ngen v = 2\ndisplay "in.dta"\nif v[1] == 3 save in, replace\nuse in, clear\n',
     None, [3, 4, 5]),
    # a nested do-file reads it; where that runs relative to the save is not read here
    ('clear\nset obs 1\ngen v = 1\nsave "in.dta", replace\ndo "sub.do"\n', {"sub.do": 'use "in.dta", clear\n'},
     [1, 4]),
])
def test_ambiguous_order_refuses_before_anything_is_staged(tmp_path, monkeypatch, do, extra, lines):
    case, cache = deposit(tmp_path, monkeypatch, do, {"in.dta": dta(tmp_path, [1])}, extra)
    before = state(cache["in.dta"])
    (tmp_path / "ws").mkdir()
    (tmp_path / "ws" / "in.dta").write_bytes(b"an earlier run's file")
    with pytest.raises(Exception) as raised:
        cases.workspace(case, tmp_path / "ws")
    assert type(raised.value).__name__ == "StagingRefused"
    assert raised.value.path == "in.dta" and raised.value.lines == lines
    assert str(raised.value).startswith("staging refused for in.dta: ")
    assert os.listdir(tmp_path / "ws") == []   # fresh and empty: nothing staged, nothing from an earlier run
    assert state(cache["in.dta"]) == before


def test_inputs_the_do_file_does_not_write_are_read_only_and_leave_the_cache_mode_alone(tmp_path, monkeypatch):
    # The control the first revision lacked: a 0600 cache file the do-file only reads. Linking it and chmod-ing the
    # link would turn the cache copy 0444; this test fails on that.
    do = ('use "ro.dta", clear\nuse "keep.dta", clear\nsave "out.dta", replace\n'
          'use "out.dta", clear\nsave "new.dta", replace\n')
    case, cache = deposit(tmp_path, monkeypatch, do,
                          {"keep.dta": dta(tmp_path, [1]), "ro.dta": dta(tmp_path, [2]), "out.dta": dta(tmp_path, [9])},
                          modes={"ro.dta": 0o444})
    before = {name: state(p) for name, p in cache.items()}
    assert cases.write_plan(case) == {"out.dta": "write-before-read"}
    root = Path(cases.workspace(case, tmp_path / "ws"))
    printed = replay(root)
    assert "file out.dta saved" in printed and "file new.dta saved" in printed
    for name, p in cache.items():
        assert state(p) == before[name], name                            # bytes, mode and inode, every cache file
        assert os.stat(p).st_nlink == 1, name
    assert stat.S_IMODE(before["keep.dta"][1]) == 0o600
    keep = os.stat(root / "keep.dta")
    assert keep.st_ino != before["keep.dta"][2]                          # a private copy, not a link to the 0600 file
    assert stat.S_IMODE(keep.st_mode) == 0o444 and not os.access(root / "keep.dta", os.W_OK)
    assert (root / "keep.dta").read_bytes() == cache["keep.dta"].read_bytes()
    ro = os.stat(root / "ro.dta")
    assert ro.st_ino != before["ro.dta"][2] and stat.S_IMODE(ro.st_mode) == 0o444
    out = os.stat(root / "out.dta")
    assert out.st_ino != before["out.dta"][2] and os.access(root / "out.dta", os.W_OK)


def test_cache_mode_change_after_staging_cannot_open_the_workspace_copy(tmp_path, monkeypatch):
    case, cache = deposit(
        tmp_path, monkeypatch, "set obs 2\ngen v = 1\nlocal output keep.dta\nsave `output', replace\n",
        {"keep.dta": dta(tmp_path, [99, 100])}, modes={"keep.dta": 0o444},
    )
    root = Path(cases.workspace(case, tmp_path / "ws"))
    cache["keep.dta"].chmod(0o600)
    after_mode_change = state(cache["keep.dta"])
    assert not os.access(root / "keep.dta", os.W_OK)
    assert not (root / "keep.dta").samefile(cache["keep.dta"])
    with pytest.raises(Exception, match="PermissionError"):
        replay(root)
    assert state(cache["keep.dta"]) == after_mode_change


def test_a_macro_built_save_target_is_not_resolved_and_stays_read_only(tmp_path, monkeypatch):
    case, _ = deposit(tmp_path, monkeypatch, 'use "keep.dta", clear\nsave "`f\'", replace\n',
                      {"keep.dta": dta(tmp_path, [1])})
    assert cases.write_plan(case) == {}
    root = Path(cases.workspace(case, tmp_path / "ws"))
    assert not os.access(root / "keep.dta", os.W_OK)
