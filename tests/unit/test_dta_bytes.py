"""`use` then `save` keeps text bytes that are not valid UTF-8.

Witness: a release-118 Dataverse deposit in open case 51WMNS (CC0) holds single Latin-1 bytes (`ED`, `D3`) in three
notes; a plain `use` + `save` on the engine before this change wrote `EF BF BD` over each one. In the cached
open-case files, three of 55 .dta files carry such bytes: notes in 51WMNS and 3ZVRIQ, and one str22 value with three
Latin-1 bytes in HWMZII. Since release 14, strings are byte strings: an invalid byte displays oddly but is kept, and
converting it is the user's own choice. The engine keeps it as a surrogate escape and writes the same byte back to the
file and the log, and counts it as one byte in string lengths. All text below is invented.

The fixture is written by our writer with ASCII placeholders and then patched at the byte level, so the bytes under
test never pass through the code being tested on their way in.
"""
import io
import os
import re
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "engine"))

from ose import commands  # noqa: E402,F401
from ose.dataset import Dataset, Variable  # noqa: E402
from ose.dta import read_dta, write_dta  # noqa: E402
from ose.interp import Interp  # noqa: E402

# placeholder -> Latin-1 bytes; same length, so no length field or offset changes
PATCHES = [
    (b"PueblQ", b"Puebl\xed"),       # variable note
    (b"EDICIQN", b"EDICI\xd3N"),       # dataset note
    (b"CiudQ", b"Ciud\xe1"),           # variable label
    (b"SQ Line", b"S\xe3 Line"),       # str value
    (b"SZ Line", b"S\xe9 Line"),       # a second value that differs only in the invalid byte
    (b"ToQito", b"To\xf1ito"),         # value-label text
    (b"Data Q", b"Data \xe9"),         # dataset label
]


def make_fixture(path):
    ds = Dataset(
        [Variable("codmpio", "double", np.array([1.0, 2.0]), "%9.0g", "CiudQ", "dep"),
         Variable("place", "str9", np.array(["SQ Line", "SZ Line"], dtype=object), "%9s", "", "")],
        label="Data Q",
        value_labels={"dep": {1: "ToQito"}},
        chars={"_dta": {"note0": "1", "note1": "EDICIQN"}, "codmpio": {"note0": "1", "note1": "PueblQ"}},
    )
    write_dta(ds, str(path))
    raw = path.read_bytes()
    for old, new in PATCHES:
        assert raw.count(old) == 1, old
        raw = raw.replace(old, new)
    path.write_bytes(raw)
    return raw


def strip_timestamp(raw):
    return re.sub(rb"<timestamp>.*?</timestamp>", b"", raw, count=1, flags=re.S)


def run(src, tmp_path):
    p = tmp_path / "t.do"
    p.write_text(src)
    it = Interp(cwd=str(tmp_path), out=io.StringIO())
    it.run_file(str(p))
    return it


def test_use_save_keeps_invalid_utf8_bytes(tmp_path):
    original = make_fixture(tmp_path / "src.dta")
    run("use src\nsave out\n", tmp_path)
    saved = (tmp_path / "out.dta").read_bytes()
    assert b"\xef\xbf\xbd" not in saved
    for _, new in PATCHES:
        assert saved.count(new) == 1, new
    assert strip_timestamp(saved) == strip_timestamp(original)


def test_invalid_bytes_stay_distinct_and_count_as_bytes(tmp_path):
    make_fixture(tmp_path / "src.dta")
    ds = read_dta(str(tmp_path / "src.dta"))
    a, b = ds.vars[1].data
    assert a != b and "�" not in a + b
    assert ds.vars[0].label.encode("utf-8", "surrogateescape") == b"Ciud\xe1"
    it = run("use src\ngen n = strlen(place)\ngen u = ustrlen(place)\n", tmp_path)
    assert list(it.ds.var("n").data) == [7.0, 7.0]
    assert list(it.ds.var("u").data) == [7.0, 7.0]


def test_log_writes_the_original_byte(tmp_path):
    make_fixture(tmp_path / "src.dta")
    run("use src\nlog using l.log, text replace\ndisplay place[1]\nlog close\n", tmp_path)
    text = (tmp_path / "l.log").read_bytes()
    assert b"S\xe3 Line" in text and b"\xef\xbf\xbd" not in text


def test_valid_utf8_unchanged(tmp_path):
    ds = Dataset([Variable("s", "str12", np.array(["Pueblí"], dtype=object), "%12s", "Ciudá", "")],
                 chars={"s": {"note0": "1", "note1": "EDICIÓN"}})
    write_dta(ds, str(tmp_path / "u.dta"))
    back = read_dta(str(tmp_path / "u.dta"))
    assert back.vars[0].data[0] == "Pueblí" and back.vars[0].label == "Ciudá"
    assert back.chars["s"]["note1"] == "EDICIÓN"


def test_browser_transcript_shows_replacement_character(tmp_path):
    """A page receives text, not bytes: the kept byte shows as U+FFFD there, as a UTF-8 reader shows it."""
    from ose.web import run_with_outputs
    raw = make_fixture(tmp_path / "src.dta")
    log, _, _, code = run_with_outputs("use src\ndisplay place[1]\n", {"src.dta": raw})
    assert code == 0
    assert "S\ufffd Line" in log
    log.encode("utf-8")  # no surrogate escape reaches the page


def test_cli_transcript_and_stdout_write_the_original_byte(tmp_path):
    """The command-line runner writes the kept byte to --transcript and to stdout, as the log does."""
    import subprocess
    make_fixture(tmp_path / "src.dta")
    (tmp_path / "t.do").write_text("use src\ndisplay place[1]\n")
    engine = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "engine"))
    env = dict(os.environ, PYTHONPATH=engine, PYTHONIOENCODING="utf-8")
    base = [sys.executable, "-s", "-m", "ose", "run", str(tmp_path / "t.do"), "--cwd", str(tmp_path)]
    p = subprocess.run(base + ["--transcript", str(tmp_path / "t.log")], cwd=tmp_path, env=env, capture_output=True)
    assert p.returncode == 0, p.stderr
    text = (tmp_path / "t.log").read_bytes()
    assert b"S\xe3 Line" in text and b"\xef\xbf\xbd" not in text
    p = subprocess.run(base, cwd=tmp_path, env=env, capture_output=True)
    assert p.returncode == 0, p.stderr
    assert b"S\xe3 Line" in p.stdout and b"\xef\xbf\xbd" not in p.stdout


@pytest.mark.parametrize("io_encoding, expected", [
    # a handler the caller chose stays: valid text and the kept byte both print, as that handler says
    ("cp1252:replace", [b"?", b"S? Line"]),
    ("cp1252:backslashreplace", [b"\\u6f22", b"S\\udce3 Line"]),
    ("utf-8:replace", ["漢".encode("utf-8"), b"S? Line"]),
])
def test_cli_stdout_keeps_the_callers_error_handler(tmp_path, io_encoding, expected):
    """Raw-byte passthrough replaces only the default strict handler; a caller's own handler is left alone."""
    import subprocess
    make_fixture(tmp_path / "src.dta")
    (tmp_path / "t.do").write_text('display "漢"\nuse src\ndisplay place[1]\n', encoding="utf-8")
    engine = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "engine"))
    env = dict(os.environ, PYTHONPATH=engine, PYTHONIOENCODING=io_encoding)
    cmd = [sys.executable, "-s", "-m", "ose", "run", str(tmp_path / "t.do"), "--cwd", str(tmp_path)]
    p = subprocess.run(cmd, cwd=tmp_path, env=env, capture_output=True)
    assert p.returncode == 0, p.stderr
    shown = [line.rstrip(b"\r") for line in p.stdout.split(b"\n")]
    for want in expected:
        assert want in shown, (want, p.stdout)


ESTTAB = "use f\nappend using f\nappend using f\ngen x = mod(_n * 7, 5)\neststo: reg codmpio x\n"


def test_rtf_table_writes_the_kept_byte_as_a_hex_escape(tmp_path):
    """RTF is ASCII text; the kept byte goes in as its own \\'hh escape, as a raw byte in an \\ansi document reads.

    Before this, the escape step raised on the surrogate and `esttab using *.rtf` stopped with an internal error.
    """
    from ose.rtf import escape
    assert escape("Ciud\udce1 é") == "Ciud\\'e1 \\u233?"
    make_fixture(tmp_path / "f.dta")
    run(ESTTAB + "esttab using t.rtf, se label replace\n", tmp_path)
    raw = (tmp_path / "t.rtf").read_bytes()
    raw.decode("ascii")
    assert b"Ciud\\'e1" in raw


def test_svg_export_draws_the_kept_byte_as_replacement_character(tmp_path):
    """SVG is UTF-8 XML and cannot hold the raw byte: the axis title shows U+FFFD, and the file stays valid UTF-8.

    Before this, `graph export *.svg` and `graph save` stopped with an internal error on the surrogate.
    """
    make_fixture(tmp_path / "f.dta")
    run("use f\ngen x = _n\ntwoway scatter codmpio x\ngraph export g.svg, replace\ngraph save g.gph, replace\n",
        tmp_path)
    for name in ("g.svg", "g.gph"):
        text = (tmp_path / name).read_bytes().decode("utf-8")
        assert "Ciud�" in text and "\udce1" not in text


def test_saved_graph_state_refuses_the_kept_byte(tmp_path):
    """catplot and vioplot keep a redraw state that must be XML text: a label with a kept byte is refused loudly."""
    from ose.commands import catplot
    from ose.errors import Unsupported
    it = Interp(cwd=str(tmp_path), out=io.StringIO())
    it.ds = Dataset([Variable("arm", "byte", np.array([0, 0, 1, 1]), "%8.0g", "", "armlab"),
                     Variable("response", "byte", np.array([0, 1, 1, 1]))],
                    value_labels={"armlab": {0: "Ciud\udce1", 1: "Other"}})
    with pytest.raises(Unsupported):
        catplot.cmd_catplot(it, "arm response, recast(bar) percent(arm) asyvar")
