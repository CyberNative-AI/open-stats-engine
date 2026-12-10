"""Harness path maps derived from authored do-file lines."""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "harness"))
import run as R  # noqa: E402

DO = '* header\ncd "/Users/a/My Project"\nimport delimited "/Users/a/My Project/d.csv"\ncd C:\\work\\x\n'


def _case(tmp_path, maps, text=DO):
    (tmp_path / "x.do").write_bytes(text.encode())
    return {"id": "t", "dofile": "x.do", "path_maps": maps}


def test_no_maps_no_args(tmp_path):
    assert R.case_path_maps({"id": "t", "dofile": "x.do"}, str(tmp_path)) == []


def test_quoted_cd_line(tmp_path):
    c = _case(tmp_path, [{"cd_line": 2, "local": "."}])
    assert R.case_path_maps(c, str(tmp_path)) == ["--path-map", "/Users/a/My Project=."]


def test_bare_cd_line_and_crlf(tmp_path):
    c = _case(tmp_path, [{"cd_line": 4, "local": "data"}], text=DO.replace("\n", "\r\n"))
    assert R.case_path_maps(c, str(tmp_path)) == ["--path-map", "C:\\work\\x=data"]


@pytest.mark.parametrize("m", [
    {"cd_line": 1, "local": "."},                       # not a cd
    {"cd_line": 3, "local": "."},                       # names the directory, but is not a cd
    {"cd_line": 0, "local": "."},
    {"cd_line": 99, "local": "."},
    {"cd_line": True, "local": "."},
    {"cd_line": "2", "local": "."},
    {"author": "/Users/a/My Project", "local": "."},    # literal author text is not accepted
    {"cd_line": 2, "local": ""},
    {"cd_line": 2, "local": "/srv"},                    # absolute LOCAL
    {"cd_line": 2, "local": "\\srv"},
    {"cd_line": 2, "local": "../x"},                    # escapes the workspace
    {"cd_line": 2, "local": "a\\..\\..\\x"},
])
def test_bad_maps_refused(tmp_path, m):
    with pytest.raises(ValueError):
        R.case_path_maps(_case(tmp_path, [m]), str(tmp_path))


def test_bare_cd_line_keeps_the_whole_argument(tmp_path):
    case = _case(tmp_path, [{"cd_line": 2, "local": "."}],
                 text="* header\r\n    cd [choose the directory]   \r\n")
    assert R.case_path_maps(case, str(tmp_path)) == ["--path-map", "[choose the directory]=."]


def test_semicolon_mode_cd_drops_statement_semicolon(tmp_path):
    # open PKWF1G: `cd k:/a/b;` under `#delimit ;`; the ";" ends the statement and is not in the directory
    text = "#delimit ;\ncd k:/a/b;\n#delimit cr\ncd C:/c;\n"
    c = _case(tmp_path, [{"cd_line": 2, "local": "."}, {"cd_line": 4, "local": "."}], text=text)
    assert R.case_path_maps(c, str(tmp_path)) == ["--path-map", "k:/a/b=.", "--path-map", "C:/c;=."]


@pytest.mark.parametrize(("command", "author"), [
    ('use "/authors/field work using notes/readings.dta", clear', "/authors/field work using notes"),
    ('u ~/papers/input/readings', "~/papers/input"),
    ('use year using "/authors/archive/readings.dta", clear', "/authors/archive"),
    (r'merge 1:1 key using "C:\work folder\readings", keep(match)', r"C:\work folder"),
    ('joinby key using "/authors/archive/readings.dta" // comment', "/authors/archive"),
    ('infile year using ~/readings.txt', "~/"),
])
def test_read_line_uses_literal_files_directory(tmp_path, command, author):
    case = _case(tmp_path, [{"read_line": 2, "local": "data"}], text=f"* header\r\n{command}\r\n")
    assert R.case_path_maps(case, str(tmp_path)) == ["--path-map", f"{author}=data"]


@pytest.mark.parametrize("line", [
    '* use "/authors/archive/readings"',
    'cd "/authors/archive"',
    'use relative/readings',
    'u ~other/reads',
    'u ~/archive/../reads',
    "infile year using ~/archive/`file'",
    'merge 1:1 key using "/authors/archive/readings',
    'infile year using "/authors/archive/"',
    'joinby key using a b',
    'save "/authors/archive/readings"',
    'merge 1:1 key using ///\n"/authors/archive/readings"',
])
def test_read_line_refuses_without_one_literal_author_path(tmp_path, line):
    case = _case(tmp_path, [{"read_line": 1, "local": "data"}], text=line + "\n")
    with pytest.raises(ValueError, match="invalid path_maps entry"):
        R.case_path_maps(case, str(tmp_path))


@pytest.mark.parametrize("entry", [
    {"read_line": 1, "local": "/absolute"},
    {"read_line": 1, "local": r"C:\absolute"},
    {"read_line": 1, "local": "data/../out"},
    {"read_line": 1, "local": 42},
    {"read_line": 1, "cd_line": 1, "local": "data"},
    {"read_line": 1, "local": "data", "author": "/override"},
    {"read_line": True, "local": "data"},
])
def test_invalid_read_line_entries(tmp_path, entry):
    case = _case(tmp_path, [entry], text="u ~/inputs/readings\n")
    with pytest.raises(ValueError, match="invalid path_maps entry"):
        R.case_path_maps(case, str(tmp_path))


def test_read_line_ignores_block_comments(tmp_path):
    case = _case(tmp_path, [{"read_line": 2, "local": "data"}], text="/*\nu ~/inputs/readings\n*/\n")
    with pytest.raises(ValueError, match="invalid path_maps entry"):
        R.case_path_maps(case, str(tmp_path))
