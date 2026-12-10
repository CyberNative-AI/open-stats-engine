import io
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine"))

from ose import missing as M  # noqa: E402
from ose.errors import Unsupported  # noqa: E402
from ose.interp import Interp  # noqa: E402


@pytest.fixture
def session(tmp_path):
    path = tmp_path / "main.do"
    out = io.StringIO()
    it = Interp(cwd=str(tmp_path), out=out)

    def run(script):
        path.write_text(script)
        it.run_file(path)

    return it, out, run


@pytest.mark.parametrize("prefix", ["quietly", "capture", "cap qui"])
def test_input_comments_missing_and_end(session, prefix):
    it, out, run = session
    run(f"{prefix} input x y\n.2 .\n* 5 6\n\n  -3e1 .b\nend\ngenerate z = _n\n")
    assert it.ds.names() == ["x", "y", "z"]
    assert it.ds.find("x").type == "float"
    assert it.ds.find("x").data.tolist() == [float(np.float32(.2)), -30]
    assert it.ds.find("y").data.tolist() == [M.SYSMISS, M.EXT["b"]]
    assert it.ds.find("z").data.tolist() == [1, 2]
    assert ".2 ." not in out.getvalue()
    assert it.rc == 0


def test_nested_run_leaves_caller_lines_and_default_double(session):
    it, out, run = session
    (Path(it.cwd) / "helper.do").write_text("input x\n.2\nend\ngenerate y = _n\n")
    run("set type double\nrun helper.do\ngenerate z = y + 1\n")
    assert it.ds.find("x").type == "double"
    assert it.ds.find("x").data.tolist() == [.2]
    assert it.ds.find("z").data.tolist() == [2]
    assert "input x" not in out.getvalue()


def test_program_terminates_after_its_input_block(session):
    it, _, run = session
    run("program make_data\nquietly input x\n2\nend\ngenerate y = x + 1\nend\nmake_data\n")
    assert it.ds.find("y").data.tolist() == [3]


@pytest.mark.parametrize("prefix", ["", "quietly noisily "])
def test_visible_input_refuses_without_echoing_data_rows(session, prefix):
    it, out, run = session
    with pytest.raises(Unsupported, match="input with output shown"):
        run(f"{prefix}input x\n246\nend\n")
    assert not it.ds.vars
    assert "246" not in out.getvalue()


@pytest.mark.parametrize("script", [
    "capture input x y\n1 2\n3\nend",
    "quietly input x\n1\n2 3\nend",
    "quietly input x\n1\ntext\nend",
    "quietly input x\n1\n.aq\nend",
    "quietly input x\n1\nend x",
    "quietly input str10 x\n1\nend",
    "quietly input x double y\n1 2\nend",
    "quietly input\nend",
    "quietly input x x\n1 2\nend",
    "quietly input x, label\n1\nend",
    "quietly input x, automatic\n1\nend",
])
def test_unsupported_input_does_not_create_partial_data(session, script):
    it, _, run = session
    with pytest.raises(Unsupported) as error:
        run(script)
    assert error.value.cmd == "input"
    assert not it.ds.vars
    assert it.quiet == 0


def test_input_requires_no_variables_or_observations(session):
    it, _, run = session
    with pytest.raises(Unsupported, match="empty dataset"):
        run("set obs 2\ngenerate x = 7\nquietly input y\n1\nend\n")
    assert it.ds.names() == ["x"]
    assert it.ds.find("x").data.tolist() == [7, 7]
