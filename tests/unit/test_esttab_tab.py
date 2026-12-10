"""Tab-delimited exports from invented stored regression fits."""
import io
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine"))

from ose import commands  # noqa: E402,F401
from ose.dataset import Dataset, Variable  # noqa: E402
from ose.errors import StataError, Unsupported  # noqa: E402
from ose.interp import Interp  # noqa: E402

BASE_CALL = "esttab short long using results.txt"
OPTIONS = (
    'tab b(3) se(3) label nobaselevels nomtitles nonumbers eqlabels(none) '
    'interaction(" + ") r2 scalars(N) title("Shipping times") star(+ 0.10 ++ 0.05 +++ 0.01) replace'
)


@pytest.fixture
def stored(tmp_path):
    area = np.repeat([0., 1., 2.], 32)
    rush = np.tile(np.repeat([0., 1.], 16), 3)
    day = np.tile(np.arange(16, dtype=float), 6)
    noise = np.tile([-.4, .7, -.5, .2, .6, -.8, .3, -.1], 12)
    time = 9.37 + 1.51 * (area == 1) - 1.83 * (area == 2) + 2.39 * rush
    time += rush * (.79 * (area == 1) - 1.34 * (area == 2)) + noise
    time += .016 * day * area
    ds = Dataset([
        Variable("area", "double", area, vlabel="areas"),
        Variable("rush", "double", rush, vlabel="speeds"),
        Variable("day", "double", day),
        Variable("elapsed", "double", time, label="Delivery time"),
    ], value_labels={
        "areas": {0: "City", 1: "Outer ring", 2: "Rural"},
        "speeds": {0: "Ordinary", 1: "Priority"},
    })
    log = io.StringIO()
    it = Interp(cwd=str(tmp_path), out=log)
    it.ds = ds
    it.dispatch("quietly regress elapsed i.area##i.rush if day < 10")
    it.dispatch("estimates store short")
    it.dispatch("quietly regress elapsed i.area##i.rush")
    it.dispatch("estimates store long")
    return it, log


def test_full_tab_file_and_replace_notes(stored, tmp_path):
    it, log = stored
    it.dispatch(f"{BASE_CALL}, {OPTIONS}")
    path = tmp_path / "results.txt"
    # Each cell has an independent group mean. The interaction is a difference
    # of differences, with the degrees of freedom reduced by the six cell means.
    assert path.read_bytes() == (
        b"Shipping times\n\n\n"
        b"Outer ring\t1.582+++\t1.630+++\n\t(0.248)\t(0.187)\n\n"
        b"Rural\t-1.686+++\t-1.590+++\n\t(0.248)\t(0.187)\n\n"
        b"Priority\t2.390+++\t2.390+++\n\t(0.248)\t(0.187)\n\n"
        b"Outer ring + Priority\t0.790++\t0.790+++\n\t(0.351)\t(0.265)\n\n"
        b"Rural + Priority\t-1.340+++\t-1.340+++\n\t(0.351)\t(0.265)\n\n"
        b"Constant\t9.400+++\t9.370+++\n\t(0.175)\t(0.132)\n\n"
        b"Observations\t60\t96\n"
        b"R-squared\t0.943\t0.944\n\n"
        b"Standard errors in parentheses\n"
        b"+ p<0.10, ++ p<0.05, +++ p<0.01\n"
    )
    assert log.getvalue().splitlines()[-2:] == [
        "(file results.txt not found)", "(output written to results.txt)",
    ]
    path.write_bytes(b"previous export")
    with pytest.raises(StataError, match="already exists"):
        it.dispatch(f"{BASE_CALL}, {OPTIONS.removesuffix(' replace')}")
    assert path.read_bytes() == b"previous export"
    log.seek(0)
    log.truncate()
    it.dispatch(f"{BASE_CALL}, {OPTIONS}")
    assert log.getvalue().splitlines() == ["(output written to results.txt)"]


def test_tab_formats_and_optional_headings(stored, tmp_path):
    it, _ = stored
    it.dispatch(f'{BASE_CALL}, tab b(%8.2f) se(4) interaction(" versus ") nonumbers')
    body = (tmp_path / "results.txt").read_text()
    assert body.startswith("\telapsed\telapsed\n\n1.area\t1.58***\t1.63***\n")
    assert "1.area versus 1.rush\t0.79*\t0.79**\n" in body
    assert "R-squared" not in body
    it.dispatch(f"{BASE_CALL}, tab label nomtitles replace")
    assert (tmp_path / "results.txt").read_text().startswith("\t(1)\t(2)\n\nOuter ring")


def test_nobaselevels_filters_single_terms_and_interactions_before_comparing_models(stored, tmp_path):
    it, _ = stored
    est = it.estimates["long"]
    est["_fullnames"] = ["0b.area", "0b.area#1.rush", *est["_colnames"]]
    it.dispatch(f"{BASE_CALL}, {OPTIONS}")
    assert b"City" not in (tmp_path / "results.txt").read_bytes()


@pytest.mark.parametrize(("call", "message"), [
    (f"{BASE_CALL}, b(3)", "fixed-width text"),
    (f"{BASE_CALL}, tab nogaps", "option nogaps"),
    (f"{BASE_CALL}, tab eqlabels(custom)", r"eqlabels\(\) requires none"),
    (f"{BASE_CALL}, tab scalars(N r2)", r"scalars\(\) requires N"),
    ("esttab short long using absent/results.txt, tab", "target directory missing"),
])
def test_tab_option_refusals(stored, tmp_path, call, message):
    it, _ = stored
    with pytest.raises(Unsupported, match=message):
        it.dispatch(call)
    assert not (tmp_path / "results.txt").exists()
    assert not (tmp_path / "absent").exists()


def test_tab_refuses_unlike_coefficient_lists(stored, tmp_path):
    it, _ = stored
    it.dispatch("quietly regress elapsed i.area")
    it.dispatch("estimates store fewer")
    with pytest.raises(Unsupported, match="identical coefficient lists"):
        it.dispatch("esttab short fewer using results.txt, tab nobaselevels")
    assert not (tmp_path / "results.txt").exists()


def test_tab_refuses_missing_value_label(stored, tmp_path):
    it, _ = stored
    del it.ds.value_labels["areas"][1]
    with pytest.raises(Unsupported, match=r"missing value label for 1\.area"):
        it.dispatch(f"{BASE_CALL}, {OPTIONS}")
    assert not (tmp_path / "results.txt").exists()


def test_tab_refuses_multiple_equations(stored, tmp_path):
    it, _ = stored
    it.estimates["long"]["_eqnames"] = ["first", "second"]
    with pytest.raises(Unsupported, match="long has multiple equations"):
        it.dispatch(f"{BASE_CALL}, {OPTIONS}")
    assert not (tmp_path / "results.txt").exists()


@pytest.mark.parametrize(("b", "variance", "df", "digits", "message"), [
    (1.125, .01, 90, 2, "exact rounding tie"),
    (2.2, 1., 3, 3, r"star for 1\.area differs"),
    (2.2, 0., 90, 3, "zero standard error"),
    (np.inf, 1., 90, 3, "nonfinite estimate"),
])
def test_tab_numeric_refusals_preserve_existing_file(stored, tmp_path, b, variance, df, digits, message):
    it, _ = stored
    target = tmp_path / "results.txt"
    target.write_bytes(b"previous export")
    est = it.estimates["long"]
    j = est["_colnames"].index("1.area")
    est["_b"][j], est["V"][j, j], est["df_r"] = b, variance, df
    with pytest.raises(Unsupported, match=message):
        it.dispatch(f"{BASE_CALL}, {OPTIONS.replace('b(3)', f'b({digits})')}")
    assert target.read_bytes() == b"previous export"
