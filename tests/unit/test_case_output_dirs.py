"""Output directories a case manifest stages before the replay (invented data and file names).

The open conjoint case writes tables under Tables/ and graph exports under Figures/. The deposit has the do-file and
its log but no folders, so the harness must stage both. A test that stages its own folder would hide a manifest that
does not.
"""

import hashlib
import io
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "harness"))
sys.path.insert(0, str(ROOT / "engine"))

import cases  # noqa: E402
from ose import commands  # noqa: E402,F401
from ose.errors import StataError  # noqa: E402
from ose.interp import Interp  # noqa: E402

CASE = ROOT / "tests" / "cases" / "open" / "dv-9N6PBH-conjointanalysis.json"


def stage(tmp_path, monkeypatch, dirs):
    """Build a workspace through the harness from a one-file case that lists these output directories."""
    cache = tmp_path / "cache"
    monkeypatch.setattr(cases, "CACHE", str(cache))
    (cache / "dataverse").mkdir(parents=True)
    payload = b"* invented\n"
    (cache / "dataverse" / "1").write_bytes(payload)
    case = {"files": [{"path": "plot.do", "file_id": 1, "sha256": hashlib.sha256(payload).hexdigest()}],
            "dofile": "plot.do", "dirs": list(dirs)}
    return Path(cases.workspace(case, tmp_path / "ws"))


def plot_then_export(root, target):
    """Draw an invented graph, then export it. Returns what the export printed."""
    out = io.StringIO()
    it = Interp(cwd=str(root), out=out)
    for line in ("clear", "set obs 6", "gen double x = _n", "gen double y = x^2 / 10", "twoway scatter y x"):
        it.exec_line(line)
    out.seek(0)
    out.truncate()
    it.exec_line(f"graph export {target}, as(png) replace")
    return out.getvalue()


def manifest_dirs():
    return json.loads(CASE.read_text())["dirs"]


def test_manifest_stages_both_author_directories():
    assert manifest_dirs() == ["Tables", "Figures"]


def test_missing_figures_directory_stops_the_export_with_603(tmp_path, monkeypatch):
    root = stage(tmp_path, monkeypatch, [d for d in manifest_dirs() if d != "Figures"])
    assert (root / "Tables").is_dir() and not (root / "Figures").exists()
    with pytest.raises(StataError) as raised:
        plot_then_export(root, "Figures/choice_invented.png")
    assert raised.value.rc == 603
    assert not (root / "Figures").exists()


def test_manifest_directories_let_the_same_export_write(tmp_path, monkeypatch):
    root = stage(tmp_path, monkeypatch, manifest_dirs())
    assert (root / "Figures").is_dir() and not any((root / "Figures").iterdir())
    printed = plot_then_export(root, "Figures/choice_invented.png")
    assert (root / "Figures" / "choice_invented.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert printed.splitlines()[-1] == "file Figures/choice_invented.png saved as PNG format"


def test_tables_directory_is_still_staged_and_writable(tmp_path, monkeypatch):
    root = stage(tmp_path, monkeypatch, manifest_dirs())
    assert (root / "Tables").is_dir() and not any((root / "Tables").iterdir())
    it = Interp(cwd=str(root), out=io.StringIO())
    for line in ("clear", "set obs 6", "gen double x = _n", "save Tables/c_invented.dta, replace"):
        it.exec_line(line)
    assert (root / "Tables" / "c_invented.dta").stat().st_size > 0


def test_stage_creates_only_inside_the_workspace(tmp_path, monkeypatch):
    stage(tmp_path, monkeypatch, manifest_dirs())
    assert sorted(p.name for p in tmp_path.iterdir()) == ["cache", "ws"]
