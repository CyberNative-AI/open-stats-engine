"""postfile, post, postclose, postutil clear with invented data."""

import io
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine"))

from ose import commands  # noqa: E402,F401
from ose import missing as M  # noqa: E402
from ose.dataset import Dataset, Variable  # noqa: E402
from ose.errors import StataError, Unsupported  # noqa: E402
from ose.interp import Interp  # noqa: E402


def session(tmp_path):
    out = io.StringIO()
    it = Interp(cwd=str(tmp_path), out=out)
    x = np.array([1.5, 2.25, 4.0, 10.1], dtype=np.float64)
    it.ds = Dataset([Variable("x", "double", x)])
    return it, out


def run(it, *lines):
    for line in lines:
        it.exec_line(line)


def test_round_trip_types_and_values(tmp_path):
    it, out = session(tmp_path)
    run(it,
        "tempfile f",
        "tempname h",
        "postfile `h' str12 name double m float f byte b int i long l using `f', replace",
        "summarize x",
        "post `h' (\"alpha\") (r(mean)) (r(mean)) (3) (-7) (100000)",
        "post `h' (\"b c\") (.) (1/3) (100) (32740) (-5)",
        "postclose `h'",
        "use `f', clear")
    ds = it.ds
    assert ds.names() == ["name", "m", "f", "b", "i", "l"]
    assert [v.type for v in ds.vars] == ["str12", "double", "float", "byte", "int", "long"]
    assert ds.N == 2
    assert ds.var("name").data.tolist() == ["alpha", "b c"]
    mean = np.mean([1.5, 2.25, 4.0, 10.1])
    assert ds.var("m").data[0] == mean              # double keeps every bit
    assert ds.var("m").data[1] == M.SYSMISS
    assert ds.var("f").data[0] == float(np.float32(mean))   # float rounds as generate does
    assert ds.var("f").data[1] == float(np.float32(1 / 3))
    assert ds.var("b").data.tolist() == [3, 100]
    assert ds.var("i").data.tolist() == [-7, 32740]
    assert ds.var("l").data.tolist() == [100000, -5]


def test_no_type_means_float_and_type_list_forms(tmp_path):
    it, _ = session(tmp_path)
    run(it,
        "tempfile f",
        "postfile h a b double c d double(e g) using `f', replace",
        "post h (1/3) (2/3) (1/3) (2/3) (1/3) (2/3)",
        "postclose h",
        "use `f', clear")
    # A type covers the one name or the parenthesised group it is attached to; a bare name is float.
    assert [v.type for v in it.ds.vars] == ["float", "float", "double", "float", "double", "double"]
    assert it.ds.var("a").data[0] == float(np.float32(1 / 3))
    assert it.ds.var("c").data[0] == 1 / 3
    assert it.ds.var("d").data[0] == float(np.float32(2 / 3))
    assert it.ds.var("g").data[0] == 2 / 3


def test_loop_with_continuation_and_locals(tmp_path):
    it, _ = session(tmp_path)
    do = tmp_path / "t.do"
    do.write_text(
        "tempfile f\n"
        "postutil clear\n"
        "tempname rowsink\n"
        "postfile `rowsink' str8 v double ///\n"
        "    lo hi using `f', replace\n"
        "foreach v in x {\n"
        "    quietly summarize `v'\n"
        "    local a = r(min)\n"
        "    local b = r(max)\n"
        "    post `rowsink' (\"`v'\") (`a') ///\n"
        "             (`b')\n"
        "}\n"
        "postclose `rowsink'\n"
        "use `f', clear\n")
    it.run_file(str(do), echo=False)
    assert it.ds.var("v").data.tolist() == ["x"]
    assert it.ds.var("lo").data[0] == float(np.float32(1.5))
    assert it.ds.var("hi").data[0] == float(np.float32(10.1))


def test_replace_note_only_for_a_new_tempfile(tmp_path):
    it, out = session(tmp_path)
    run(it, "tempfile f", "postfile h double a using `f', replace")
    assert out.getvalue().startswith("(file ") and out.getvalue().rstrip().endswith("not found)")
    run(it, "postclose h")
    out.truncate(0)
    out.seek(0)
    run(it, "postfile h double a using `f', replace")   # the file exists now: no note
    assert out.getvalue() == ""
    run(it, "postutil clear")
    out.truncate(0)
    out.seek(0)
    run(it, f"postfile h double a using \"{tmp_path}/new.dta\", replace")
    assert out.getvalue() == ""                           # not witnessed for a named file: no guess


def test_named_file_gets_dta_suffix_and_existing_needs_replace(tmp_path):
    it, _ = session(tmp_path)
    run(it, "postfile h double a using out, replace", "post h (1)", "postclose h")
    assert (tmp_path / "out.dta").exists()
    with pytest.raises(StataError) as e:
        run(it, "postfile h double a using out")
    assert e.value.rc == 602


def test_postutil_clear_closes_without_writing(tmp_path):
    it, _ = session(tmp_path)
    run(it, "postfile h double a using out, replace", "post h (1)", "postutil clear")
    assert not (tmp_path / "out.dta").exists()
    with pytest.raises(StataError):
        run(it, "post h (2)")
    run(it, "postutil clear")                              # nothing open: still fine


def test_constants_post_with_no_data_in_memory(tmp_path):
    it, _ = session(tmp_path)
    run(it, "clear", "tempfile f", "postfile h double a str5 s float b using `f', replace",
        "post h (1/3) (\"hi\") (2^2)", "postclose h", "use `f', clear")
    assert it.ds.N == 1
    assert it.ds.var("a").data[0] == 1 / 3 and it.ds.var("s").data[0] == "hi" and it.ds.var("b").data[0] == 4


def test_empty_post_writes_zero_observations(tmp_path):
    it, _ = session(tmp_path)
    run(it, "postfile h str5 s double a using out, replace", "postclose h", "use out, clear")
    assert it.ds.N == 0 and it.ds.names() == ["s", "a"]


@pytest.mark.parametrize("line,rc", [
    ("post h (\"s\")", 198),                     # too few expressions
    ("post h (\"s\") (2) (3)", 198),             # too many
    ("post h (\"s\") (\"t\")", 109),             # string into a numeric column
    ("post h (1) (2)", 109),                     # number into a string column
    ("post nohandle (\"s\") (2)", 198),
    ("post h (\"waytoolong\") (1)", 198),        # longer than str3
])
def test_errors(tmp_path, line, rc):
    it, _ = session(tmp_path)
    run(it, "postfile h str3 s double a using out, replace")
    with pytest.raises(StataError) as e:
        run(it, line)
    assert e.value.rc == rc and not isinstance(e.value, Unsupported)


def test_integer_types_refuse_values_that_do_not_fit(tmp_path):
    it, _ = session(tmp_path)
    run(it, "postfile h byte b using out, replace")
    with pytest.raises(StataError):
        run(it, "post h (101)")
    with pytest.raises(StataError):
        run(it, "post h (1.5)")
    run(it, "post h (.)", "postclose h", "use out, clear")
    assert it.ds.var("b").data[0] == M.SYSMISS


@pytest.mark.parametrize("line", [
    "postfile h double a using out, every(10)",
    "postfile h strL a using out",
    "post h 1",
    "postutil dir",
])
def test_unsupported_forms(tmp_path, line):
    it, _ = session(tmp_path)
    run(it, "postfile h double a using out, replace")
    with pytest.raises(Unsupported):
        run(it, line)


def test_second_handle_and_duplicate_names(tmp_path):
    it, _ = session(tmp_path)
    run(it, "postfile h double a using o1, replace")
    with pytest.raises(StataError):
        run(it, "postfile h double a using o2, replace")
    with pytest.raises(StataError):
        run(it, "postfile g double a a using o2, replace")
    run(it, "postfile g double a using o2, replace", "post g (2)", "post h (1)", "postclose g", "postclose h")
    assert (tmp_path / "o1.dta").exists() and (tmp_path / "o2.dta").exists()
