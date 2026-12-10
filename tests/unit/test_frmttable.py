"""Matrix table display, snapshot and export using invented values and titles."""

import io
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine"))

from ose import commands  # noqa: E402,F401
from ose.errors import Unsupported  # noqa: E402
from ose.interp import Interp  # noqa: E402
from test_esttab_rtf import rtf_rows  # noqa: E402

STORE = "frmttable, store(screen) sfmt(" + ",".join(["f"] * 8) + ") statmat(scores)"
TOP = '"", North, "", South, "", East, "", West, ""'
BOTTOM = '"", low, high, low, high, low, high, low, high, Gap'
PAIRS = ";".join(f"1,{column},2" for column in (2, 4, 6, 8))
EXPORT = (
    'outreg using "score table.doc", replace plain replay(screen) '
    f'nocenter multicol({PAIRS}) note("") ctitles({TOP} \\ {BOTTOM})'
)


@pytest.fixture
def dispatch(tmp_path):
    output = io.StringIO()
    it = Interp(cwd=str(tmp_path), out=output)
    # The witness is a harness replay at --linesize 57: printed width 56 (set_width, not `set linesize`).
    it.set_width(56)
    it.dispatch("matrix scores = J(2,8,23.678)")
    it.dispatch("matrix scores[2,1] = 0.305")

    def run(call):
        output.seek(0)
        output.truncate()
        it.dispatch(call)
        return output.getvalue().splitlines()

    run.set_width = it.set_width
    return run, output


def test_display_replay_and_rtf_keep_the_snapshot(dispatch, tmp_path):
    run, _ = dispatch
    shown = run(STORE)
    rule = "-" * 56
    assert [line.rstrip() for line in shown] == [
        "", rule, (" 23.68 " * 8).rstrip(), (" 0.30  " + " 23.68 " * 7).rstrip(), rule, "",
    ]
    assert not list(tmp_path.iterdir())
    run("matrix scores[2,1] = 99.87")
    replayed = run(EXPORT)
    assert sum(line.strip().startswith("--------") for line in replayed) == 6
    assert sum(line.split().count("0.30") for line in replayed) == 1
    assert "99.87" not in "\n".join(replayed)
    output = tmp_path / "score table.doc"
    assert rtf_rows(output) == [
        ["", "North", "", "South", "", "East", "", "West", "", ""],
        ["", "low", "high", "low", "high", "low", "high", "low", "high", "Gap"],
        ["", *(["23.68"] * 8), ""],
        ["", "0.30", *(["23.68"] * 7), ""],
    ]
    header, *rest = [line for line in output.read_text().splitlines() if line.startswith(r"\trowd")]
    assert header.count(r"\clmgf") == header.count(r"\clmrg") == 4
    assert all(r"\clmgf" not in line and r"\clmrg" not in line for line in rest)


@pytest.mark.parametrize("setup", ["set linesize 64", "matrix scores[2,1] = 678.9142",
                                  "matrix scores[2,1] = .", "matrix scores[2,1] = -3.4"])
def test_unsupported_display_leaves_no_snapshot(dispatch, tmp_path, setup):
    run, output = dispatch
    run(setup)
    with pytest.raises(Unsupported):
        run(STORE)
    assert output.getvalue() == ""
    with pytest.raises(Unsupported, match="unavailable"):
        run(EXPORT)
    assert output.getvalue() == ""
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("call", [
    STORE,
    EXPORT.replace("note(\"\")", 'note("text")'),
    EXPORT.replace(PAIRS, "1,2,3"),
    EXPORT.replace(TOP, TOP + ', ""'),
    'outreg using "score table.doc", replay(screen) replace',
])
def test_unwitnessed_replays_or_duplicate_store_refuse(dispatch, tmp_path, call):
    run, output = dispatch
    run(STORE)
    with pytest.raises(Unsupported):
        run(call)
    assert output.getvalue() == ""
    assert not list(tmp_path.iterdir())
    run(EXPORT)


def test_matrix_replace_refuses_an_existing_output(dispatch, tmp_path):
    run, output = dispatch
    run(STORE)
    destination = tmp_path / "score table.doc"
    destination.write_bytes(b"original content")
    with pytest.raises(Unsupported, match="overwrite"):
        run(EXPORT)
    assert output.getvalue() == ""
    assert sorted(tmp_path.iterdir()) == [destination]
    assert destination.read_bytes() == b"original content"


def test_column_count_comes_from_the_matrix(dispatch, tmp_path):
    run, _ = dispatch
    run.set_width(42)
    run("matrix six = J(1,6,12.5)")
    shown = run("frmttable, statmat(six) store(six) sfmt(f,f,f,f,f,f)")
    assert [line.rstrip() for line in shown] == ["", "-" * 42, (" 12.50 " * 6).rstrip(), "-" * 42, ""]
    with pytest.raises(Unsupported, match="one f per"):
        run("frmttable, statmat(six) store(other) sfmt(f,f,f)")
    assert not list(tmp_path.iterdir())


def test_paired_headings_refuse_an_odd_column_count(dispatch, tmp_path):
    run, output = dispatch
    run.set_width(49)
    run("matrix seven = J(2,7,23.678)")
    run("frmttable, statmat(seven) store(seven) sfmt(f,f,f,f,f,f,f)")
    output.seek(0)
    output.truncate()
    with pytest.raises(Unsupported, match="even number"):
        run('outreg using "odd.doc", replace plain replay(seven) nocenter '
            f'multicol({PAIRS}) note("") '
            'ctitles("", A, "", B, "", C, "", D \\ "", a, b, c, d, e, f, g, Gap)')
    assert output.getvalue() == ""
    assert not list(tmp_path.iterdir())
