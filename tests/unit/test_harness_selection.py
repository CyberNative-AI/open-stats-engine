"""Harness `selection_from` (decision §15): replay the suffix of the authored do-file a do-editor selection ran."""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "harness"))
import run as R  # noqa: E402

DO = b"* setup\nssc install foo, replace\n\n*** 1. analysis\nuse d.dta, clear\nsummarize x\n"


def _case(tmp_path, start, text=DO, **extra):
    (tmp_path / "x.do").write_bytes(text)
    case = {"id": "t", "dofile": "x.do", "files": [], "selection_from": start}
    case.update(extra)
    return case


def test_no_selection_runs_the_authored_file(tmp_path):
    (tmp_path / "x.do").write_bytes(DO)
    case = {"id": "t", "dofile": "x.do", "files": []}
    assert R.case_entrypoint(case, str(tmp_path), str(tmp_path)) == str(tmp_path / "x.do")


def test_suffix_from_the_named_line_byte_for_byte(tmp_path):
    entry = R.case_entrypoint(_case(tmp_path, 4), str(tmp_path), str(tmp_path))
    assert os.path.basename(entry) == "_ose_selection_x.do"
    assert open(entry, "rb").read() == b"*** 1. analysis\nuse d.dta, clear\nsummarize x\n"


def test_crlf_lines_kept(tmp_path):
    entry = R.case_entrypoint(_case(tmp_path, 5, DO.replace(b"\n", b"\r\n")), str(tmp_path), str(tmp_path))
    assert open(entry, "rb").read() == b"use d.dta, clear\r\nsummarize x\r\n"


def test_with_initial_dataset_preload_comes_first(tmp_path):
    (tmp_path / "d.dta").write_bytes(b"")
    case = _case(tmp_path, 6, initial_dataset="d.dta", files=[{"path": "d.dta", "sha256": "0"}])
    entry = R.case_entrypoint(case, str(tmp_path), str(tmp_path))
    assert open(entry, "rb").read() == b'quietly use "d.dta", clear\nsummarize x\n'


@pytest.mark.parametrize("start", [0, 1, 7, 99, -3, True, "4", 4.0])
def test_bad_line_refused(tmp_path, start):
    with pytest.raises(ValueError, match="invalid selection_from"):
        R.case_entrypoint(_case(tmp_path, start), str(tmp_path), str(tmp_path))


@pytest.mark.parametrize("text,start", [
    (b"reg y x ///\n  , robust\nsummarize\n", 2),          # cuts a /// continuation
    (b"/* a\nnote */\nsummarize\n", 2),                     # inside a block comment
    (b"#delimit ;\nreg y\n x;\nsummarize;\n", 3),          # a ; statement can span the cut
    (b"#d ;\nreg y x;\n#d cr\nsummarize\n", 4),            # any #delimit before the cut, even reset
])
def test_cut_inside_a_statement_refused(tmp_path, text, start):
    with pytest.raises(ValueError, match="cuts a statement"):
        R.case_entrypoint(_case(tmp_path, start, text), str(tmp_path), str(tmp_path))


def test_open_case_3kkggb_starts_after_its_install_lines():
    """The authors' log (Dataverse 6054477) shows a do-editor run beginning at section 1, do-file line 14; their
    `ssc install` lines 10-12 never ran in it. The manifest says so and nothing else."""
    import json
    here = os.path.join(os.path.dirname(__file__), "..", "cases", "open",
                        "dv-3KKGGB-Zeitz_Leblang_Migrants_Financial_Globalization.json")
    case = json.load(open(here))
    assert case["selection_from"] == 14
