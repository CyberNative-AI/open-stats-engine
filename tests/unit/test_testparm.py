"""Joint Wald constraints after linear regression and after PCSE."""
import io
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine"))

from ose import commands  # noqa: E402,F401
from ose.dataset import Dataset, Variable  # noqa: E402
from ose.errors import Unsupported  # noqa: E402
from ose.interp import Interp  # noqa: E402


@pytest.mark.parametrize("xt", [False, True])
def test_plain_and_many_factor_constraints(xt):
    rng = np.random.default_rng(8)
    group = np.repeat(np.arange(1, 13), 9)
    period = np.tile(np.arange(1, 10), 12)
    x = rng.standard_normal(len(group))
    y = 3 + x + group / 3 + rng.standard_normal(len(group))
    data = dict(group=group, period=period, x=x, y=y)
    out = io.StringIO()
    it = Interp(out=out)
    it.ds = Dataset([Variable(name, "double", value.astype(float)) for name, value in data.items()])
    if xt:
        it.exec_line("xtset group period")
        it.exec_line("xtpcse y x i.group, hetonly corr(ar1)")
    else:
        it.exec_line("regress y x i.group")
    it.exec_line("testparm x i.group")
    b, v = it.e["_b"][:-1], it.e["V"][:-1, :-1]
    wald = b @ np.linalg.solve(v, b)
    if xt:
        assert it.r["chi2"] == pytest.approx(wald)
        assert it.r["p"] == pytest.approx(stats.chi2.sf(wald, 12))
        assert "chi2( 12)" in out.getvalue()
    else:
        assert it.r["F"] == pytest.approx(wald / 12)
        assert it.r["p"] == pytest.approx(stats.f.sf(wald / 12, 12, len(y) - 13))
        assert "F( 12,    95)" in out.getvalue()
    assert it.r["df"] == 12
    assert " (10)  10.group = 0" in out.getvalue()
    assert " (12)  12.group = 0" in out.getvalue()
    assert "  1.group = 0" not in out.getvalue()
    with pytest.raises(Unsupported, match="with options"):
        it.exec_line("testparm i.group, equal")
