"""Check the public browser build's notice inventory and the PDF graph notice signal.

Runs without network. The runtime files are stand-ins with the pinned names, because the
inventory judges which files are served and their notices, not the runtime's bytes (build.py
pins those by SHA-256). The PDF signal checks use the native engine with generated do-files.
"""
import contextlib
import csv
import hashlib
import importlib.util
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
WEB = ROOT / "web"
sys.path.insert(0, str(ROOT / "engine"))

from ose.web import run_with_browser_outputs, run_with_outputs  # noqa: E402


def load(name):
    spec = importlib.util.spec_from_file_location(f"web_{name}", WEB / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


build = load("build")
inventory = load("inventory")

RUNTIME_FILES = (*build.RUNTIME_ASSETS, "numpy-2.2.5-cp313-cp313-pyemscripten_2025_0_wasm32.whl",
                 "scipy-1.14.1-cp313-cp313-pyemscripten_2025_0_wasm32.whl")


class BrowserNotices(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.tmp = Path(temp.name)
        self.root = self.tmp / "build"
        (self.root / "pyodide").mkdir(parents=True)
        for name in RUNTIME_FILES:
            (self.root / "pyodide" / name).write_bytes(name.encode())
        patch = mock.patch.object(build, "BUILD", self.root)
        patch.start()
        self.addCleanup(patch.stop)
        build.stage_workspace()

    def run_inventory(self, out="inventory.tsv"):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            status = inventory.main(["--root", str(self.root), "--out", str(self.tmp / out)])
        return status, err.getvalue()

    def test_notice_files_match_their_recorded_source_hashes(self):
        with (WEB / "notices/sources.tsv").open() as file:
            rows = list(csv.DictReader(file, delimiter="\t"))
        self.assertEqual(len(rows), 64)
        files = sorted(p.relative_to(WEB / "notices").as_posix()
                       for p in (WEB / "notices").rglob("*") if p.is_file())
        self.assertEqual(files, sorted([r["notice_path"] for r in rows]
                                       + ["README.txt", "files.tsv", "sources.tsv"]))
        for row in rows:
            data = (WEB / "notices" / row["notice_path"]).read_bytes()
            self.assertEqual((len(data), hashlib.sha256(data).hexdigest()),
                             (int(row["bytes"]), row["sha256"]), row["notice_path"])

    def test_build_stages_notices_and_inventory_passes(self):
        self.assertTrue((self.root / "third-party-notices/scipy/openblas/OpenBLAS.txt").is_file())
        self.assertEqual((self.root / "LICENSE.txt").read_bytes(), (ROOT / "LICENSE").read_bytes())
        self.assertEqual(self.run_inventory(), (0, ""))
        rows = [line.split("\t") for line in (self.tmp / "inventory.tsv").read_text().splitlines()]
        self.assertEqual(rows[0], ["path", "bytes", "sha256", "notice"])
        paths = [r[0] for r in rows[1:]]
        self.assertEqual(paths, sorted(paths))
        self.assertEqual(len(paths), len(set(paths)))
        self.assertEqual([p for p in paths if "examples/" in p or p.endswith((".dta", ".do"))], [])
        for path, size, digest, notice in rows[1:]:
            self.assertTrue(notice, path)
            self.assertEqual(int(size), (self.root / path).stat().st_size)
            self.assertEqual(digest, hashlib.sha256((self.root / path).read_bytes()).hexdigest())

    def test_inventory_is_deterministic(self):
        self.assertEqual(self.run_inventory("a.tsv")[0], 0)
        self.assertEqual(self.run_inventory("b.tsv")[0], 0)
        self.assertEqual((self.tmp / "a.tsv").read_bytes(), (self.tmp / "b.tsv").read_bytes())

    def test_ose_zip_does_not_depend_on_file_times(self):
        first = (self.root / "ose.zip").read_bytes()
        touched = next((ROOT / "engine/ose").rglob("*.py"))
        before = touched.stat().st_mtime_ns
        try:
            os.utime(touched, ns=(before + 10**12, before + 10**12))
            build.stage_workspace()
        finally:
            os.utime(touched, ns=(before, before))
        self.assertEqual((self.root / "ose.zip").read_bytes(), first)

    def test_rebuild_restages_notices_after_prune(self):
        build.prune(dict.fromkeys(RUNTIME_FILES))
        self.assertFalse((self.root / "third-party-notices").exists())
        build.stage_workspace()
        self.assertTrue((self.root / "third-party-notices/README.txt").is_file())

    def test_inventory_refuses_unlisted_or_author_files(self):
        for extra in ("examples/figure-a1.do", "final.dta", "stray.txt"):
            with self.subTest(extra=extra):
                path = self.root / extra
                path.parent.mkdir(exist_ok=True)
                path.write_text("x")
                status, err = self.run_inventory("refused.tsv")
                self.assertEqual(status, 1)
                self.assertIn(extra, err)
                self.assertFalse((self.tmp / "refused.tsv").exists())
                path.unlink()

    def test_inventory_refuses_a_missing_notice_and_a_missing_file(self):
        (self.root / "third-party-notices/scipy/openblas/OpenBLAS.txt").unlink()
        (self.root / "pyodide/python_stdlib.zip").unlink()
        status, err = self.run_inventory()
        self.assertEqual(status, 1)
        self.assertIn("pyodide/python_stdlib.zip: listed in web/notices/files.tsv but not served", err)

    def test_inventory_refuses_a_notice_directory_with_no_files(self):
        for entry in (self.root / "third-party-notices/numpy").rglob("*"):
            if entry.is_file():
                entry.unlink()
        status, err = self.run_inventory()
        self.assertEqual(status, 1)
        self.assertIn("notice third-party-notices/numpy/ is not in the build", err)

    def test_inventory_refuses_a_link(self):
        (self.root / "link.txt").symlink_to(self.root / "index.html")
        status, err = self.run_inventory()
        self.assertEqual(status, 1)
        self.assertIn("link.txt: is a link", err)


class BrowserPdfWrites(unittest.TestCase):
    graph = "set obs 5\ngenerate x = _n\nhistogram x, frequency\n"

    def test_quiet_writes_and_transcript_only_lines(self):
        for prefix in ("quietly", "qui", "capture"):
            with self.subTest(prefix=prefix):
                log, graphs, csvs, code, written = run_with_browser_outputs(
                    self.graph + f"{prefix} graph export fig.pdf, replace\n", {}
                )
                self.assertEqual((graphs, csvs, code, written), ([], [], 0, ["fig.pdf"]))
                self.assertNotIn("file fig.pdf saved as PDF format\n", log)

        log, graphs, csvs, code, written = run_with_browser_outputs(
            'display "file x.pdf saved as PDF format"\n', {"input.pdf": b"%PDF-1.4\n"}
        )
        self.assertIn("\nfile x.pdf saved as PDF format\n", log)
        self.assertEqual((graphs, csvs, code, written), ([], [], 0, []))

        _, _, _, code, written = run_with_browser_outputs(
            self.graph + "capture graph export absent/fig.pdf, replace\n", {}
        )
        self.assertEqual((code, written), (0, []))

    def test_mixed_formats_and_native_outputs(self):
        script = self.graph + (
            "quietly graph export output/fig.svg, as(pdf)\n"
            "quietly graph export output/hidden.csv, as(pdf)\n"
            "graph export output/usable.png\n"
            "graph export output/replaced.svg, as(pdf)\n"
            "graph export output/replaced.svg, replace\n"
        )
        log, graphs, csvs, code, written = run_with_browser_outputs(script, {}, ("output",))
        self.assertEqual((csvs, code), ([], 0))
        self.assertEqual(written, ["output/fig.svg", "output/hidden.csv", "output/replaced.svg"])
        self.assertEqual([name for name, _ in graphs], ["output/replaced.svg", "output/usable.png"])
        self.assertTrue(graphs[0][1].startswith(b"<svg "))
        self.assertTrue(graphs[1][1].startswith(b"\x89PNG\r\n\x1a\n"))

        native_log, native_graphs, native_csvs, native_code = run_with_outputs(script, {}, ("output",))
        self.assertEqual((native_log, native_code), (log, code))
        self.assertEqual(native_graphs[1:], graphs)
        self.assertEqual(native_graphs[0][0], "output/fig.svg")
        self.assertTrue(native_graphs[0][1].startswith(b"%PDF-"))
        self.assertEqual(native_csvs[0][0], "output/hidden.csv")
        self.assertTrue(native_csvs[0][1].startswith(b"%PDF-"))


if __name__ == "__main__":
    unittest.main()
