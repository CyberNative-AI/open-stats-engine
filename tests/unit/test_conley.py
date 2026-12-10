"""Spatial HAC regression checked against dense least squares and scalar pair sums."""
import io
import math
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine"))

from ose import commands  # noqa: E402,F401
from ose.dataset import Dataset, Variable  # noqa: E402
from ose.errors import Unsupported  # noqa: E402
from ose.interp import Interp  # noqa: E402
from ose.missing import SYSMISS  # noqa: E402

OPTIONS = "lat(north) lon(east) timevar(wave) panelvar(grid) distcutoff(100)"


def invented_panel():
    rng = np.random.default_rng(1231)
    grid = np.repeat(np.arange(10), 4)
    wave = np.tile([1, 2, 4, 7], 10)
    north = 46 + rng.uniform(0, 1.5, 10)[grid]
    east = -3 + rng.uniform(0, 3, 10)[grid]
    pressure = rng.normal(size=len(grid))
    humidity = rng.normal(size=len(grid))
    heat = .35 * pressure - .8 * humidity + grid / 7 + wave / 3 + rng.normal(size=len(grid))
    return dict(heat=heat, pressure=pressure, humidity=humidity, offset=np.ones(len(grid)),
                north=north, east=east, wave=wave, grid=grid)


def session(data):
    transcript = io.StringIO()
    it = Interp(out=transcript)
    it.ds = Dataset([Variable(name, "double", np.asarray(val, dtype=float))
                     for name, val in data.items()])
    return it, transcript


def pair_reference(data, regressors, fixed, lag):
    """Use indicator regression for absorption and loop over ordered pairs."""
    north, east, wave, grid = (data[name] for name in ("north", "east", "wave", "grid"))
    y = data["heat"]
    X = np.column_stack([data[name] for name in regressors])
    if fixed:
        indicators = np.column_stack([grid == j for j in np.unique(grid)]
                                     + [wave == j for j in np.unique(wave)[1:]])
        y = y - indicators @ np.linalg.lstsq(indicators, y, rcond=None)[0]
        X = X - indicators @ np.linalg.lstsq(indicators, X, rcond=None)[0]
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ b
    meat = np.zeros((len(b), len(b)))
    for i in range(len(y)):
        for j in range(len(y)):
            if wave[i] == wave[j]:
                d = math.sqrt((111 * (north[i] - north[j])) ** 2
                              + (111 * math.cos(math.radians(north[i])) * (east[i] - east[j])) ** 2)
                weight = max(0, (100 - d) / 100) if fixed else float(d <= 100)
            elif grid[i] == grid[j] and abs(wave[i] - wave[j]) <= lag:
                gap = abs(wave[i] - wave[j])
                weight = (1 - gap) / (lag + 1) if fixed else (lag + 1 - gap) / (lag + 1)
            else:
                continue
            meat += weight * e[i] * e[j] * np.outer(X[i], X[j])
    inv = np.linalg.inv(X.T @ X)
    return b, inv @ ((meat + meat.T) / 2) @ inv


@pytest.mark.parametrize("fixed, lag, step", [(False, 0, 1), (False, 2, 100), (True, 0, 1), (True, 2, 1)])
def test_coefficients_covariance_and_store(fixed, lag, step):
    data = invented_panel()
    data["wave"] = data["wave"] * step
    data["north"][7] = SYSMISS
    data["pressure"][15] = SYSMISS
    data["include"] = (np.arange(len(data["heat"])) % 9 != 0).astype(float)
    regressors = ["pressure", "humidity"] if fixed else ["pressure", "humidity", "offset"]
    cmd = "reg2hdfespatial" if fixed else "ols_spatial_HAC"
    it, out = session(data)
    lag_option = f" lagcutoff({lag})" if lag else ""
    it.exec_line(f"{cmd} heat press hum*{' offset' if not fixed else ''} if include in 2/39, "
                 f"{OPTIONS}{lag_option}")
    idx = np.arange(len(data["heat"]))
    keep = (idx >= 1) & (idx <= 38) & (data["include"] != 0) & (idx != 7) & (idx != 15)
    selected = {name: values[keep] for name, values in data.items()}
    b, V = pair_reference(selected, regressors, fixed, lag)
    np.testing.assert_allclose(it.e["_b"], b, atol=1e-10, rtol=0)
    np.testing.assert_allclose(it.e["V"], V, atol=1e-10, rtol=0)
    np.testing.assert_array_equal(it.e["V"], it.e["V"].T)
    it.exec_line("eststo fitted")
    assert it.estimates["fitted"]["N"] == keep.sum()
    assert it.estimates["fitted"]["df_r"] == keep.sum() - len(b)
    assert it.estimates["fitted"]["_colnames"] == regressors
    assert f"SERIAL CORRELATION KERNAL CUTOFF: {lag} PERIODS" in out.getvalue()
    assert ("LINEAR BARTLETT WINDOW" in out.getvalue()) == fixed
    assert "      Coef.   Std. Err." in out.getvalue()
    assert "_cons" not in out.getvalue()
    lines = out.getvalue().rstrip("\n").split("\n")
    assert (lines[-1] == it.cwd) == fixed
    assert lines[-2 if fixed else -1].startswith("-" * 70)
    with pytest.raises(Unsupported, match=f"esttab model fitted from {cmd}"):
        it.exec_line("esttab fitted, se")


@pytest.mark.parametrize("varlist, option", [
    ("heat pressure", "bartlett"),
    ("heat pressure", "dropvar"),
    ("heat pressure", "star"),
    ("heat pressure [aw=humidity]", ""),
    ("heat i.grid", ""),
])
def test_refuses_outside_scope(varlist, option):
    it, out = session(invented_panel())
    with pytest.raises(Unsupported):
        it.exec_line(f"ols_spatial_HAC {varlist}, {OPTIONS} {option}")
    assert it.e == {}
    assert out.getvalue() == ""


def test_refuses_absorbed_regressor():
    it, out = session(invented_panel())
    with pytest.raises(Unsupported, match="collinear"):
        it.exec_line(f"reg2hdfespatial heat pressure wave, {OPTIONS}")
    assert it.e == {}
    assert out.getvalue() == ""


def test_omits_panel_invariant_control():
    data = invented_panel()
    data["fixture"] = data["grid"] % 3
    it, out = session(data)
    it.exec_line(f"reg2hdfespatial heat pressure fixture humidity, {OPTIONS} lagcutoff(2)")
    assert it.e["_colnames"] == ["pressure", "humidity"]
    assert "INDEPENDANT VARIABLES:  pressure humidity" in out.getvalue()


def test_least_squares_refuses_serial_pairs_inside_cutoff():
    it, out = session(invented_panel())
    with pytest.raises(Unsupported, match="lagcutoff"):
        it.exec_line(f"ols_spatial_HAC heat pressure offset, {OPTIONS} lagcutoff(1)")
    assert it.e == {}
    assert out.getvalue() == ""


@pytest.mark.parametrize("name", ["ols_spatial_HAC", "reg2hdfespatial"])
@pytest.mark.parametrize("route", ["define", "run"])
def test_own_program_with_native_name_refuses(tmp_path, name, route):
    """Decisions 14: a do-file's own program never replaces the native command."""
    definition = f"program define {name}\n  display 1\nend\n"
    if route == "run":
        (tmp_path / "helper.ado").write_text(definition)
        script = 'run "helper.ado"\n'
    else:
        script = definition
    (tmp_path / "main.do").write_text(script)
    it = Interp(cwd=str(tmp_path), out=io.StringIO())
    with pytest.raises(Unsupported, match=f"program name {name} is reserved"):
        it.run_file(tmp_path / "main.do")
