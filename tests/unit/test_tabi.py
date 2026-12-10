"""tabi: 2x2 table layout and Fisher's exact p-values against an exact integer reference."""
from fractions import Fraction
import io
from math import comb
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine"))

from ose import commands  # noqa: E402,F401
from ose.dataset import Dataset, Variable  # noqa: E402
from ose.errors import Unsupported  # noqa: E402
from ose.interp import Interp  # noqa: E402


def _exact(a, b, c, d):
    r1, c1, n = a + b, a + c, a + b + c + d
    support = range(max(0, r1 + c1 - n), min(r1, c1) + 1)
    prob = {k: Fraction(comb(c1, k) * comb(n - c1, r1 - k), comb(n, r1)) for k in support}
    two = sum(p for p in prob.values() if p <= prob[a])
    upper = sum(p for k, p in prob.items() if k >= a)
    lower = sum(p for k, p in prob.items() if k <= a)
    one = upper if a * n > r1 * c1 else lower
    return float(two), float(one)


def _session():
    out = io.StringIO()
    it = Interp(out=out)
    it.ds = Dataset([Variable("kept", "double", np.array([4.0, 5.0]))])
    return it, out


@pytest.mark.parametrize("cells", [(31, 12, 9, 27), (7, 15, 13, 6), (120, 118, 97, 101), (3, 0, 1, 5)])
def test_fisher_p_values_match_an_exact_reference(cells):
    it, _ = _session()
    a, b, c, d = cells
    it.dispatch(f"tabi {a} {b} \\ {c} {d}")
    two, one = _exact(a, b, c, d)
    assert it.r["p_exact"] == pytest.approx(two, abs=1e-12)
    assert it.r["p1_exact"] == pytest.approx(one, abs=1e-12)
    assert it.r["N"] == a + b + c + d


def test_layout_and_data_left_alone():
    it, out = _session()
    it.dispatch("tabi 31 12\\9 27")
    two, one = _exact(31, 12, 9, 27)
    assert out.getvalue().splitlines() == [
        "",
        "           |          col",
        "       row |         1          2 |     Total",
        "-----------+----------------------+----------",
        "         1 |        31         12 |        43 ",
        "         2 |         9         27 |        36 ",
        "-----------+----------------------+----------",
        "     Total |        40         39 |        79 ",
        "",
        f"           Fisher's exact =                 {two:.3f}",
        f"   1-sided Fisher's exact =                 {one:.3f}",
        "",
    ]
    assert [v.name for v in it.ds.vars] == ["kept"]


@pytest.mark.parametrize("args", [
    "31 12\\9 27, chi2", "31 12\\9 27, exact", "1 2 3\\4 5 6", "1 2\\3 4\\5 6", "0 0\\3 4",
    "4 2\\2 1", "1.5 2\\3 4",
])
def test_unseen_forms_refuse_before_printing(args):
    it, out = _session()
    with pytest.raises(Unsupported):
        it.dispatch(f"tabi {args}")
    assert out.getvalue() == ""
