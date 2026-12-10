"""Panel declarations and time operators through the interpreter's command path."""
import io
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine"))
from ose import commands, fvars  # noqa: E402,F401
from ose.dataset import Dataset, Variable  # noqa: E402
from ose.errors import StataError, Unsupported  # noqa: E402
from ose.interp import Interp  # noqa: E402
from ose.missing import EXT, SYSMISS  # noqa: E402


def session(**columns):
    it = Interp(out=io.StringIO())
    it.ds = Dataset([Variable(k, "double", np.array(v, dtype=float)) for k, v in columns.items()])
    return it


def command(it, source):
    it.transcript.seek(0)
    it.transcript.truncate()
    it.exec_line(source)
    return it.transcript.getvalue()


def values(it, var):
    return it.ds.find(var).data.tolist()


@pytest.mark.parametrize(
    ("p", "t", "balance", "gap"),
    [
        ([1, 1, 2, 2], [2, 4, 2, 4], "strongly balanced", False),
        ([1, 1, 2, 2], [2, 4, 4, 6], "weakly balanced", False),
        ([1, 1, 2], [2, 6, 4], "unbalanced", True),
    ],
)
def test_timed_panel_reports_balance_and_within_panel_gaps(p, t, balance, gap):
    it = session(p=p[::-1], t=t[::-1])
    out = command(it, "xtset p t, delta(2)")
    assert f"Panel variable: p ({balance})" in out
    end = ", but with a gap" if gap else ""      # one jump past delta (panel 1: 2 then 6)
    assert f"Time variable: t, 2 to {max(t)}{end}\n" in out
    assert "Delta: 2 units" in out
    assert list(zip(values(it, "p"), values(it, "t"))) == sorted(zip(p, t))
    assert command(it, "tsset") == out


def test_both_one_variable_forms_and_preserve_rename_drop():
    it = session(person=[2, 2, 1], t=[3, 2, 7])
    assert "person (unbalanced)" in command(it, "xtset pers")
    assert "Delta:" not in command(it, "tsset")
    out = command(it, "tsset t")
    assert "Panel variable:" not in out
    assert "\nTime variable: t, 2 to 7, but with a gap\n        Delta: 1 unit\n" in out
    assert command(it, "xtset") == out
    command(it, "preserve")
    command(it, "rename t year")
    assert "Time variable: year" in command(it, "tsset")
    command(it, "drop year")
    with pytest.raises(StataError, match="time variable not set"):
        command(it, "tsset")
    command(it, "restore")
    assert command(it, "tsset") == out


def test_failed_declaration_keeps_order_and_previous_keys():
    it = session(p=[2, 1, 1], t=[1, 2, 2], old=[3, 2, 1])
    command(it, "tsset old")
    before = values(it, "t")
    for source in ("tsset t", "xtset p t"):
        with pytest.raises(StataError, match="repeated time values") as exc:
            command(it, source)
        assert exc.value.rc == 451
        assert values(it, "t") == before
        assert "Time variable: old" in command(it, "tsset")
    for source in ("tsset old, daily", "tsset old, nodelta", "tsset old, delta(1 day)", "xtset p, delta(2)"):
        with pytest.raises(Unsupported):
            command(it, source)


def test_lag_lead_and_differences_use_keys_and_keep_missing_codes():
    it = session(p=[2, 1, 1, 1, 1, 1, SYSMISS],
                 t=[3, 3, 1, 2, 5, SYSMISS, 0],
                 x=[100, 16, 4, EXT["a"], 36, 80, 90])
    command(it, "tsset p t")
    for op, expected in [
        ("L", [SYSMISS, 4, EXT["a"], SYSMISS, SYSMISS, SYSMISS, SYSMISS]),
        ("L2", [SYSMISS, SYSMISS, 4, 16, SYSMISS, SYSMISS, SYSMISS]),
        ("F", [EXT["a"], 16, SYSMISS, SYSMISS, SYSMISS, SYSMISS, SYSMISS]),
        ("D", [SYSMISS] * 7),
    ]:
        command(it, f"gen double z = {op}.x")
        assert values(it, "z") == expected
        command(it, "drop z")
    command(it, "replace x = 9 if p == 1 & t == 2")
    command(it, "gen double z = D2.x")
    assert values(it, "z") == [SYSMISS, SYSMISS, 2, SYSMISS, SYSMISS, SYSMISS, SYSMISS]
    with pytest.raises(Unsupported):
        command(it, "gen double seasonal = S2.x")


def test_varlist_marks_out_lag_values_and_reads_outside_sample():
    it = session(t=[1, 3, 5, 9, 11], x=[10, 20, SYSMISS, 40, 50])
    command(it, "tsset t, delta(2)")
    terms = fvars.parse(it.ds, "l.x L1.x F2.x")
    names = fvars.variables(terms)
    assert names == ["L.x", "F2.x"]
    rows = np.flatnonzero(fvars.complete_cases(it.ds, ["L.x"], np.array([False, True, True, True, True])))
    assert rows.tolist() == [1, 2, 4]
    columns = fvars.design(it.ds, terms, rows)
    assert columns[0].data.tolist() == [10, 20, 40]
    assert columns[1].data.tolist() == [SYSMISS, 40, SYSMISS]
    command(it, "gen double z = L.x if t == 3")
    assert values(it, "z") == [SYSMISS, 10, SYSMISS, SYSMISS, SYSMISS]


def test_regress_with_lagged_regressor():
    it = session(t=[1, 2, 3, 4, 6, 7], x=[1, 3, 8, 4, 2, SYSMISS],
                 y=[0, 5, 7, 11, 0, 3])
    command(it, "tsset t")
    command(it, "reg y L.x if t > 1")
    assert it.e["N"] == 4
    assert it.e["_colnames"][0] == "L.x"
    assert it.e["_b"].tolist() == pytest.approx([1, 3])


@pytest.mark.parametrize("vce", ["", ", r", ", cluster(g)"])
def test_regress_table_names_each_lag_under_its_variable(vce):
    # A lagged regressor is shown as the variable, then its operator row, then a separator
    # (MBPNVO l.445 and l.669 layout); printing the bare name would read as the current value.
    t = list(range(1, 13))
    it = session(t=t, x=[3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8], z=[2, 7, 1, 8, 2, 8, 1, 8, 2, 8, 4, 5],
                 y=[1, 4, 2, 6, 3, 7, 2, 5, 4, 6, 3, 8], g=[1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6])
    command(it, "tsset t")
    out = command(it, "reg y l.x l3.z" + vce)
    lines = out.splitlines()
    first = next(i for i, line in enumerate(lines) if line.startswith("           x |"))
    assert lines[first] == "           x |"
    assert lines[first + 1].startswith("         L1. |  ")
    assert lines[first + 2] == "             |"
    assert lines[first + 3] == "           z |"
    assert lines[first + 4].startswith("         L3. |  ")
    assert lines[first + 5] == "             |"
    assert lines[first + 6].startswith("       _cons |  ")
