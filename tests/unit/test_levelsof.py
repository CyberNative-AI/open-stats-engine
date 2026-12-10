import io

import pytest

from ose import commands  # noqa: F401
from ose.errors import Unsupported
from ose.interp import Interp


def session(tmp_path):
    (tmp_path / "levels.csv").write_text(
        "group,place,measure\n7,South Bay,0.75\n-3,East,4\n7,East,5\n,West,6\n0,,7\n"
    )
    it = Interp(cwd=str(tmp_path), out=io.StringIO())
    it.exec_line("insheet using levels.csv, clear")
    it.transcript = io.StringIO()
    return it


def test_quiet_numeric_levels_with_qualifiers(tmp_path):
    it = session(tmp_path)
    it.exec_line("quietly levelsof group if measure > 1 in 1/4, local(items)")
    assert it.locals["items"] == "-3 7"
    assert it.transcript.getvalue() == ""


def test_strings_keep_space_inside_one_level(tmp_path):
    it = session(tmp_path)
    it.exec_line("quietly levelsof place, local(items)")
    it.exec_line("local count : word count `items'")
    assert it.locals["items"] == "`\"East\"' `\"South Bay\"' `\"West\"'"
    assert it.locals["count"] == "3"


@pytest.mark.parametrize("command", [
    "levelsof group, local(result)",
    "quietly levelsof measure, local(result)",
    "quietly levelsof group [fw=measure], local(result)",
    "quietly levelsof group place, local(result)",
    "quietly levelsof group, local(result) missing",
    "quietly levelsof group, local(result) local(result)",
])
def test_unsupported_form_leaves_local_intact(tmp_path, command):
    it = session(tmp_path)
    it.locals["result"] = "prior"
    with pytest.raises(Unsupported):
        it.exec_line(command)
    assert it.locals["result"] == "prior"
    assert it.transcript.getvalue() == ""
