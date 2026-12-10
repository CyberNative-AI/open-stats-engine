"""A continuous product label longer than the 12-column name field: split one operand per line (29188 log 2547059,
linesize 80, lines 906-907; 93GQFW log 10192546 lines 2805-2807). Invented rows and names."""
import io
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine"))

import ose.commands  # noqa: E402,F401  (registers commands; this file must pass alone)
from ose.dataset import Dataset, Variable  # noqa: E402
from ose.errors import Unsupported  # noqa: E402
from ose.interp import Interp  # noqa: E402


def fit(width, left="qv_alpha10", right="qv_beta"):
    rng = np.random.default_rng(7)
    groups = np.repeat(np.arange(20), 6)
    n = len(groups)
    a, b = rng.normal(size=n), rng.normal(size=n)
    y = 0.3 * b - 0.5 * a * b + rng.normal(size=20)[groups] + rng.normal(size=n)
    out = io.StringIO()
    it = Interp(out=out)
    it.ds = Dataset([Variable("y", "double", y), Variable(left, "double", a), Variable(right, "double", b),
                     Variable("g", "double", groups.astype(float))])
    it.exec_line(f"set linesize {width}")
    it.exec_line(f"xtreg y c.{left}##c.{right}, i(g)")
    return it, out.getvalue().splitlines()


def coefficient_rows(lines):
    start = next(i for i, line in enumerate(lines) if line.startswith("-") and "+" in line)
    end = next(i for i in range(start + 1, len(lines)) if set(lines[i]) <= {"-", "+"})
    return lines[start + 1:end]


def test_split_block_at_80_keeps_names_numbers_and_stored_fit():
    narrow, t80 = fit(80)
    wide, t100 = fit(100)
    rows80 = coefficient_rows(t80)
    k = rows80.index("c.qv_alpha10#|")
    assert rows80[k - 1] == " " * 13 + "|"
    assert rows80[k + 1].startswith("   c.qv_beta |")
    assert not any("~" in row for row in rows80)
    one_line = next(row for row in coefficient_rows(t100) if row.lstrip().startswith("c.qv_alpha10#c.qv_beta |"))
    assert rows80[k + 1].split("|", 1)[1] == one_line.split("|", 1)[1]
    assert narrow.e["_colnames"] == wide.e["_colnames"]
    for key in ("_b", "V", "_sample"):
        assert np.array_equal(narrow.e[key], wide.e[key])


def test_short_product_stays_on_one_line():
    _, lines = fit(80, "x", "z")
    assert any(row.startswith("     c.x#c.z |") for row in coefficient_rows(lines))
    assert not any(row.endswith("#|") for row in coefficient_rows(lines))


def test_operand_longer_than_field_is_refused_before_storing():
    with pytest.raises(Unsupported, match="c.qv_alpha10#c.qv_beta_long"):
        fit(80, "qv_alpha10", "qv_beta_long")
