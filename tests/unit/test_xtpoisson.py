"""Fixed-effects Poisson command, output and estimation sample on invented data."""
import io
from pathlib import Path
import re
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine"))

from ose import commands  # noqa: E402,F401
from ose.dataset import Dataset, Variable  # noqa: E402
from ose.errors import StataError, Unsupported  # noqa: E402
from ose.interp import Interp  # noqa: E402
from ose.missing import SYSMISS  # noqa: E402


def panel_data():
    rng = np.random.default_rng(8)
    panel = np.repeat(np.arange(33), 4)
    time = np.tile(np.arange(1, 5), 33)
    x = rng.normal(size=len(panel))
    x[panel == 30] = SYSMISS
    y = rng.poisson(np.exp(0.7 + 0.4 * np.minimum(x, 10))).astype(float)
    y[panel == 31] = 0
    return dict(panel=panel, time=time, x=x, still=panel + 1, y=y)


def interpreter(data):
    out = io.StringIO()
    it = Interp(out=out)
    it.ds = Dataset([Variable(name, "double", val.astype(float)) for name, val in data.items()])
    it.exec_line("xtset panel time")
    return it, out


def test_sample_notes_and_stored_results():
    data = panel_data()
    it, out = interpreter(data)
    it.exec_line("xtpoisson y x still i.time if (panel < 32 | time == 2) in 1/130, vce(robust) fe")

    expected = data["panel"] < 30
    it.exec_line("generate byte used = e(sample)")
    np.testing.assert_array_equal(it.ds.var("used").data, expected)
    np.testing.assert_array_equal(it.e["_sample"], expected)
    assert it.eval_scalar_expr("e(N)") == expected.sum()
    assert it.eval_scalar_expr("e(ll)") == it.e["ll"] < 0
    assert it.eval_scalar_expr("_b[x]") == it.e["_b"][0]
    assert it.e["_colnames"] == ["x", "2.time", "3.time", "4.time"]
    assert it.e["V"].shape == (4, 4)
    assert np.all(np.linalg.eigvalsh(it.e["V"]) > 0)
    dropped = re.findall(r"note: (\d+) groups? \((\d+) obs\) dropped because of (.+)", out.getvalue())
    assert [(int(groups), int(rows), reason) for groups, rows, reason in dropped] == [
        (1, 1, "only one obs per group"),
        (1, 4, "all zero outcomes"),
    ]
    assert "still omitted because of collinearity." in out.getvalue()
    assert "Wald chi2(4)" in out.getvalue()


def test_lag_uses_prior_rows_outside_if_and_does_not_cross_panels():
    data = panel_data()
    it, out = interpreter(data)
    it.exec_line("xtpoisson y L.x i.time if time >= 2, fe vce(robust)")
    expected = (data["time"] >= 2) & ((data["panel"] < 30) | (data["panel"] == 32))
    np.testing.assert_array_equal(it.e["_sample"], expected)
    assert it.e["_colnames"] == ["L.x", "3.time", "4.time"]
    assert "           x |\n         L1. |" in out.getvalue()
    assert out.getvalue().splitlines()[-2].strip() != "|"


@pytest.mark.parametrize("suffix", [
    ", re vce(robust)", ", pa vce(robust)", ", fe", ", fe robust",
    ", fe vce(cluster panel)", ", fe vce(robust) offset(x)",
    ", fe vce(robust) exposure(x)", ", fe vce(robust) irr",
    " [fw=y], fe vce(robust)", ", fe(a) vce(robust)", ", fe vce",
])
def test_unsupported_options(suffix):
    it, _ = interpreter(panel_data())
    with pytest.raises(Unsupported):
        it.exec_line("xtpoisson y x" + suffix)


def test_all_panels_drop():
    data = panel_data()
    data["y"][:] = 0
    it, _ = interpreter(data)
    with pytest.raises(StataError, match="no observations"):
        it.exec_line("xtpoisson y x, fe vce(robust)")


def test_cross_column_collinearity_has_no_guessed_table():
    data = panel_data()
    data["copy"] = data["x"].copy()
    it, out = interpreter(data)
    with pytest.raises(Unsupported, match="collinear with each other"):
        it.exec_line("xtpoisson y x copy, fe vce(robust)")
    assert "Wald" not in out.getvalue()
