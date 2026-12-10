from io import StringIO
from pathlib import Path
from statistics import mean, stdev
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine"))

from ose import commands  # noqa: E402,F401
from ose import missing as M  # noqa: E402
from ose.dataset import Dataset, Variable  # noqa: E402
from ose.errors import Unsupported  # noqa: E402
from ose.interp import Interp  # noqa: E402


OPTIONS = "statistics(N mean sd min max) columns(stat)"


def _interpreter():
    out = StringIO()
    it = Interp(out=out)
    it.ds = Dataset([
        Variable("measurement_long", "double", np.array([1., 3., 5., 99., 101.])),
        Variable("signal", "double", np.array([2., M.EXT["a"], 8., 99., 101.])),
        Variable("sample_keep", "byte", np.array([1., 1., 1., 0., 1.])),
    ])
    return it, out


def test_posts_per_variable_sample_moments_and_prints_matrix_table():
    it, out = _interpreter()
    it.e = {"cmd": "previous", "_b": np.zeros(1)}
    it.dispatch(f"estpost tabstat measurement_long signal if sample_keep == 1 in 1/4, {OPTIONS}")

    first, second = [1, 3, 5], [2, 8]
    assert it.e["cmd"] == "estpost"
    assert it.e["_colnames"] == ["measurement_long", "signal"]
    assert "_b" not in it.e
    for key, expected in {
        "count": [len(first), len(second)],
        "mean": [mean(first), mean(second)],
        "sd": [stdev(first), stdev(second)],
        "min": [min(first), min(second)],
        "max": [max(first), max(second)],
    }.items():
        np.testing.assert_allclose(it.e[key], [expected])
    assert out.getvalue().splitlines() == [
        "",
        "Summary statistics: count mean sd min max",
        "     for variables: measurement_long signal",
        "",
        "             |  e(count)    e(mean)      e(sd)     e(min)     e(max) ",
        "-------------+-------------------------------------------------------",
        "measuremen~g |         3          3          2          1          5 ",
        "      signal |         2          5   4.242641          2          8 ",
    ]


def test_wraps_names_at_the_session_width():
    it, out = _interpreter()
    # a session width of 40 as --linesize gives it (cut at 39); an explicit `set linesize 40` would cut at 40
    it.set_width(39)
    it.dispatch(f"estpost tabstat measurement_long signal sample_keep, {OPTIONS}")
    assert out.getvalue().splitlines()[2:4] == [
        "     for variables: measurement_long si",
        "> gnal sample_keep",
    ]


def test_posts_missing_moments_when_the_sample_is_too_small():
    it, _ = _interpreter()
    it.dispatch(f"estpost tabstat measurement_long signal in 2, {OPTIONS}")
    assert it.e["count"].tolist() == [[1, 0]]
    for key in ("mean", "min", "max"):
        assert it.e[key].tolist() == [[3, M.SYSMISS]]
    assert it.e["sd"].tolist() == [[M.SYSMISS, M.SYSMISS]]


@pytest.mark.parametrize("suffix", [
    "",
    "summarize signal, detail",
    f"tabstat signal [fw=sample_keep], {OPTIONS}",
    f"tabstat signal, {OPTIONS} by(sample_keep)",
    "tabstat signal, statistics(N mean sd min max) columns(variables)",
    "tabstat signal, statistics(N median) columns(stat)",
    "tabstat signal, statistics(N mean) columns(stat)",
    "tabstat signal, statistics(mean N sd min max) columns(stat)",
])
def test_unwitnessed_forms_stop_without_replacing_results_or_printing(suffix):
    it, out = _interpreter()
    prior = it.e
    with pytest.raises(Unsupported):
        it.dispatch(f"estpost {suffix}".strip())
    assert it.e is prior
    assert out.getvalue() == ""
