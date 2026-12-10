"""Check counterfactual margins through the command and matrix interfaces."""

import io
import math
from pathlib import Path
import sys
from xml.etree import ElementTree

import numpy as np
import pytest
from scipy.stats import t

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine"))

from ose import commands  # noqa: E402,F401
from ose.dataset import Dataset, Variable  # noqa: E402
from ose.errors import StataError, Unsupported  # noqa: E402
from ose.interp import Interp  # noqa: E402


@pytest.fixture
def expedition():
    rng = np.random.default_rng(61)
    hours = rng.normal(size=240)
    group = rng.integers(0, 2, size=240)
    season = rng.integers(0, 2, size=240)
    rain = rng.normal(size=240)
    distance = 4 + .7 * group - .9 * season + 1.2 * hours + .2 * rain + rng.normal(size=240)
    eta = -.5 + .7 * group + .3 * hours - .5 * group * hours + .75 * rain
    passed = rng.random(240) < 1 / (1 + np.exp(-eta))
    out = io.StringIO()
    it = Interp(out=out)
    it.set_width(99)
    names = ("hours", "group", "season", "rain", "distance", "passed")
    it.ds = Dataset([Variable(name, "double", np.asarray(data, dtype=float))
                     for name, data in zip(names, (hours, group, season, rain, distance, passed))])
    return it, out, hours, group, season, rain


def reset(out):
    out.seek(0)
    out.truncate()


def scalar_prediction(rows, coefficients, linear):
    """A scalar calculation independent of the command's design and delta-method code."""
    n = len(rows)
    gradient = [0.0] * len(coefficients)
    predictions = []
    for row in rows:
        index = math.fsum(x * beta for x, beta in zip(row, coefficients))
        prediction = index if linear else 1 / (1 + math.exp(-index))
        predictions.append(prediction)
        derivative = 1 if linear else prediction * (1 - prediction)
        for j, x in enumerate(row):
            gradient[j] += derivative * x / n
    return math.fsum(predictions) / n, gradient


def compare(it, expected):
    numbers, jacobian = zip(*expected)
    v = it.e["V"]
    cov = np.array([[math.fsum(g[j] * v[j, k] * h[k] for j in range(len(g)) for k in range(len(h)))
                     for h in jacobian] for g in jacobian])
    b_error = np.max(np.abs(it.r["b"].ravel() - numbers))
    se_error = np.max(np.abs(it.r["table"][1] - np.sqrt(cov.diagonal())))
    print(f"max prediction error {b_error:.3g}, max SE error {se_error:.3g}")
    assert max(b_error, se_error) < 1e-12
    np.testing.assert_allclose(it.r["V"], cov, atol=1e-12, rtol=0)


def test_marginsplot_uses_latest_ordinary_predictions(expedition):
    it, out, *_ = expedition
    it.dispatch("logit passed hours rain, robust")
    it.dispatch("quietly margins, at(hours=(2 -1 0.4))")
    result = it.r
    np.testing.assert_allclose(result["table"][1] ** 2, result["V"].diagonal())
    reset(out)

    it.dispatch("marginsplot")
    intervals, fitted = it.graph["plots"]
    x, y = fitted["series"][0]["segs"][0]
    order = [1, 2, 0]
    np.testing.assert_array_equal(x, [-1, .4, 2])
    np.testing.assert_array_equal(y, result["b"][0, order])
    np.testing.assert_array_equal(intervals["y1"], result["table"][4, order])
    np.testing.assert_array_equal(intervals["y2"], result["table"][5, order])
    assert it.r is result
    assert out.getvalue() == "\n  Variables that uniquely identify margins: hours\n"

    it.dispatch("display 1")
    with pytest.raises(Unsupported, match="preceding"):
        it.dispatch("marginsplot")
    it.dispatch("margins, at(hours=(-1 2))")
    with pytest.raises(Unsupported, match="variable unknown"):
        it.dispatch("margins, at(unknown=1)")
    with pytest.raises(Unsupported, match="preceding"):
        it.dispatch("marginsplot")
    it.dispatch("logit passed hours rain i.group, robust")
    for unsupported_grid in ("margins", "margins, at(hours=1 rain=2)", "margins group, at(hours=(-1 2))"):
        it.dispatch(unsupported_grid)
        with pytest.raises(Unsupported, match="preceding"):
            it.dispatch("marginsplot")


def test_marginsplot_exports_labeled_numeric_geometry(expedition, tmp_path):
    it, _, *_ = expedition
    it.cwd = str(tmp_path)
    it.dispatch("regress distance hours rain")
    it.dispatch("margins, at(hours=(0 1.5 3.6 5.7 8.4))")
    points = np.array([.13, .39, .24, .61, .47])
    lower = np.array([.06, .24, .20, .52, .29])
    upper = np.array([.20, .54, .28, .70, .65])
    # Feed asymmetric, nonmonotone test data through the actual plotting path.
    it.r["b"] = points.reshape(1, -1)
    it.r["table"][4:6] = np.array([lower, upper])
    it.dispatch('marginsplot, title("") xtitle("Hours, adjusted") ytitle("Expected distance") '
                'xlabel(0 "Zero" 1.5 "Low" 3.6 "Middle" 5.7 "High" 8.4 "Last") '
                'plot1(color(black)) graphregion(color(white)) legend(off)')
    assert not list(tmp_path.iterdir())
    it.dispatch("graph export sample.svg")
    root = ElementTree.parse(tmp_path / "sample.svg").getroot()
    ns = {"s": "http://www.w3.org/2000/svg"}
    ticks = {element.text: float(element.attrib["x"]) for element in root.findall("s:text[@x]", ns)}
    tick_x = [ticks[label] for label in ("Zero", "Low", "Middle", "High", "Last")]
    assert {"Hours, adjusted", "Expected distance"} <= {element.text for element in root.findall("s:text", ns)}
    assert "Fitted margin" not in ticks
    assert not any(float(element.attrib["y"]) == 14 for element in root.findall("s:text[@y]", ns))
    dots = root.findall("s:circle", ns)
    assert len(dots) == 5
    assert [float(dot.attrib["cx"]) for dot in dots] == tick_x
    assert all(dot.attrib["fill"] == "#000000" for dot in dots)
    gap = np.diff(tick_x)
    assert gap.max() / gap.min() == pytest.approx(1.8, abs=.001)
    connector, = root.findall("s:polyline", ns)
    assert connector.attrib["stroke"] == "#000000"
    assert connector.attrib["points"] == " ".join(f"{dot.attrib['cx']},{dot.attrib['cy']}" for dot in dots)
    assert root.find("s:polygon", ns).attrib["fill"] == "#ffffff"
    intervals = [line.attrib for line in root.findall("s:line", ns)
                 if line.attrib["x1"] == line.attrib["x2"] and line.attrib["stroke"] == "#222222"]
    assert [float(line["x1"]) for line in intervals] == tick_x
    dot_y = np.array([float(dot.attrib["cy"]) for dot in dots])
    slope = (dot_y[3] - dot_y[0]) / (points[3] - points[0])
    for endpoint, coord in ((lower, "y1"), (upper, "y2")):
        np.testing.assert_allclose([float(line[coord]) for line in intervals],
                                   dot_y[0] + slope * (endpoint - points[0]), atol=.02)


def test_marginsplot_scatter_with_uncapped_intervals(expedition, tmp_path):
    it, _, *_ = expedition
    it.cwd = str(tmp_path)
    it.dispatch("regress distance hours rain")
    it.dispatch("margins, at(hours=(5 -1 2))")
    result = it.r
    result["b"][0] = [4, 2, 7]
    result["table"][4:6] = [[3, 0, 6], [4.5, 3.5, 8]]
    it.dispatch('marginsplot, xlabel(, nogrid labcolor(gray)) plotopts(msymbol(O) msize(medlarge)) '
                'recastci(rspike) recast(scatter) ci1opt(lwidth(medthick) color(black)) '
                'xsize(8) ytitle("Effect, adjusted", size(medlarge) color("gray"))')
    assert it.r is result
    it.dispatch("graph export sample.svg")
    it.dispatch("graph save sample")
    reloaded = Interp(out=io.StringIO())
    reloaded.cwd = str(tmp_path)
    reloaded.dispatch('graph combine "sample.gph"')
    reloaded.dispatch("graph export combined.svg")
    ns = {"s": "http://www.w3.org/2000/svg"}
    for name, expected_title_size in (("sample.svg", 10), ("combined.svg", 6.875)):
        root = ElementTree.parse(tmp_path / name).getroot()
        assert root.find("s:polyline", ns) is None
        dots = root.findall("s:circle", ns)
        assert len(dots) == 3 and all(dot.attrib["r"] == "3.1" for dot in dots)
        spikes = [line.attrib for line in root.findall("s:line", ns) if line.attrib["stroke-width"] == "1.25"]
        assert len(spikes) == 3
        assert [dot.attrib["cx"] for dot in dots] == [spike["x1"] for spike in spikes]
        assert all(spike["x1"] == spike["x2"] for spike in spikes)
        ys = [float(dot.attrib["cy"]) for dot in dots]
        slope = (ys[1] - ys[0]) / 5
        for values, end in (([0, 6, 3], "y1"), ([3.5, 8, 4.5], "y2")):
            np.testing.assert_allclose([float(spike[end]) for spike in spikes],
                                       [ys[0] + slope * (value - 2) for value in values], atol=.02)
        title = root.find("s:text[@transform]", ns)
        assert title.text == "Effect, adjusted" and title.attrib["fill"] == "#808080"
        assert float(title.attrib["font-size"]) == pytest.approx(expected_title_size)


@pytest.mark.parametrize("options", [
    'xlabel(1 "one" 1 "again")', 'xlabel(1e999 "large")', 'xlabel(1 "one" 2)',
    'xtitle("single title", size(large))', 'title("") title("another")',
    'legend(order(1))', 'plot1(recast(bar))', 'graphregion(color(blue))', 'xlabel',
    'recast(bar)', 'recastci(rarea)', 'plotopts(msym)', 'plotopts(msym(Oh))',
    'ci1opt(lwidth)', 'xlabel(, nogrid(off))', 'xscale(log)', 'xsize(1e999)',
])
def test_marginsplot_refuses_unimplemented_options_before_drawing(expedition, options):
    it, out, *_ = expedition
    it.dispatch("histogram distance")
    it.dispatch("regress distance hours rain")
    it.dispatch("margins, at(hours=(-1 2))")
    reset(out)
    previous = it.graph
    with pytest.raises(StataError):
        it.dispatch(f"marginsplot, {options}")
    assert it.graph is previous and not out.getvalue()


def test_logit_average_with_numlist_and_interaction(expedition):
    it, out, _, _, _, rain = expedition
    it.dispatch("logit passed i.group##c.hours rain in 4/220, robust")
    fit = it.e
    assert fit["_colnames"] == ["1.group", "hours", "1.group#c.hours", "rain", "_cons"]
    reference = [scalar_prediction([(level, x, level * x, r, 1) for r in rain[3:220]],
                                   fit["_b"], False)
                 for x in [-1, 0, 1] for level in [0, 1]]

    reset(out)
    it.dispatch("margins i.group, at(hours==(-1(1)1))")
    assert it.e is fit
    assert "_at#group" in out.getvalue() and "P>|z|" in out.getvalue()
    compare(it, reference)
    it.dispatch("matrix predicted = r(b)")
    it.dispatch("matrix standard_error = r(table)")
    assert it.matrices["predicted"].a.shape == (1, 6)
    assert it.matrices["standard_error"].a.shape == (9, 6)

    it.dispatch("margins group, at(hours=(-1 0 1)) post")
    assert it.e["cmd"] == "margins"
    assert it.e["_colnames"] == [f"{profile}._at#{level}.group" for profile in [1, 2, 3] for level in [0, 1]]
    assert "df_r" not in it.e
    np.testing.assert_array_equal(it.e["_b"], it.r["b"][0])
    np.testing.assert_array_equal(it.e["V"], it.r["V"])


def test_linear_means_named_storage_and_coefplot(expedition):
    it, out, hours, _, _, _ = expedition
    it.dispatch("regress distance i.group i.season hours rain in 12/230, robust")
    fit = it.e
    expected = [scalar_prediction([(group, season, float(hours[11:230].mean()), .25, 1)], fit["_b"], True)
                for group in [0, 1] for season in [0, 1]]
    command = "margins i.group#season, at((means) _all rain=.25)"
    reset(out)
    it.dispatch(command)
    compare(it, expected)
    assert it.e is fit
    assert "(mean)" in out.getvalue() and "P>|t|" in out.getvalue()
    estimates, errors, _, _, lo, hi = it.r["table"][:6]
    critical = t.ppf(.975, fit["df_r"])
    np.testing.assert_allclose(lo, estimates - critical * errors)
    np.testing.assert_allclose(hi, estimates + critical * errors)

    reset(out)
    it.dispatch(f"eststo crossing: {command} post")
    assert "(crossing stored)" not in out.getvalue()
    stored = it.estimates["crossing"]
    assert stored["_colnames"] == ["0.group#0.season", "0.group#1.season", "1.group#0.season", "1.group#1.season"]
    np.testing.assert_allclose(stored["_b"], estimates)
    assert stored["df_r"] == fit["df_r"]
    it.dispatch("coefplot crossing, drop(_cons)")
    intervals, points = it.graph["plots"]
    assert intervals["coefs"] == stored["_colnames"]
    np.testing.assert_allclose(intervals["y1"], lo)
    np.testing.assert_allclose(intervals["y2"], hi)
    np.testing.assert_allclose(points["series"][0]["x"], estimates)


def test_atmeans_equals_means_all_and_partial_means_keeps_other_rows(expedition):
    it, _, hours, _, _, rain = expedition
    it.dispatch("logit passed i.group##c.hours rain")
    fit = it.e
    it.dispatch("margins group, atmeans")
    full_means = it.r["table"].copy()
    it.dispatch("margins group, at((means) _all)")
    np.testing.assert_array_equal(it.r["table"], full_means)

    avg = float(hours.mean())
    reference = [scalar_prediction([(level, avg, level * avg, r, 1) for r in rain], fit["_b"], False)
                 for level in [0, 1]]
    it.dispatch("margins group, at((mean) hours)")
    compare(it, reference)
    assert not np.allclose(it.r["b"], full_means[0])

    it.dispatch("margins, post")
    assert it.e["_colnames"] == ["_cons"]
    np.testing.assert_allclose(it.r["b"], [[it.ds.var("passed").data.mean()]], atol=1e-12)


def test_newest_numbered_profiles_and_table_heading(expedition):
    # Census logs 7517666:243–259 and 10263853:786–801.
    it, out, *_ = expedition
    it.dispatch("regress distance i.group hours rain, robust")
    reset(out)
    it.dispatch("margins, at(hours=(-2 0 12))")
    lines = out.getvalue().splitlines()
    assert lines[1] == "Predictive margins".ljust(59) + "Number of obs = 240"
    assert lines[2:9] == [
        "Model VCE: Robust",
        "",
        "Expression: Linear prediction, predict()",
        "1._at: hours = -2",
        "2._at: hours =  0",
        "3._at: hours = 12",
        "",
    ]
    assert lines[9] == "-" * 78
    assert lines[11] == "             |     Margin   std. err.      t    P>|t|     [95% conf. interval]"
    assert lines[13] == "         _at |"


def test_linear_two_factor_grid_uses_fit_order_for_numbered_profiles(expedition):
    it, out, hours, _, _, rain = expedition
    it.dispatch("regress distance i.season##i.group hours rain, robust")
    fit = it.e
    assert fit["_colnames"] == ["1.season", "1.group", "1.season#1.group", "hours", "rain", "_cons"]
    expected = [
        scalar_prediction([(season, group, season * group, h, r, 1) for h, r in zip(hours, rain)],
                          fit["_b"], True)
        for season in [1, 0] for group in [0, 1]
    ]
    reset(out)
    it.dispatch("margins, at(group=(0 1) season=(1 0))")
    compare(it, expected)
    original_table = out.getvalue()
    assert "2._at: season = 1\n       group  = 1\n" in original_table
    assert it.e is fit

    reset(out)
    it.dispatch("margins, at(season=(1 0) group=(0 1)) post")
    assert out.getvalue() == original_table
    assert it.e["_colnames"] == ["1._at", "2._at", "3._at", "4._at"]
    np.testing.assert_array_equal(it.e["_b"], it.r["b"][0])
    np.testing.assert_array_equal(it.e["V"], it.r["V"])


def test_mplotoffset_keeps_dimension_order_separate_from_profile_and_legend_order(expedition):
    it, out, *_ = expedition
    it.ds.var("group").data[:] = np.resize([2, 7, 13], it.ds.N)
    it.ds.var("season").data[:] = np.resize([4, 4, 4, 9, 9, 9], it.ds.N)
    it.dispatch("regress distance i.season##i.group hours rain, robust")
    it.dispatch("margins, at(group=(13 2 7) season=(9 4))")
    result = it.r
    reset(out)
    command = ("mplotoffset, offset(0.6) recast(scatter) recastci(rspike) "
               "plot1opts(msymbol(O) mcolor(black)) ci1opts(color(black)) "
               "plot2opts(msymbol(O) mcolor(gray)) ci2opts(color(gray)) "
               "legend(pos(6) col(2) title(\"\") order(4 3) label(3 \"Four\") label(4 \"Nine\"))")
    it.dispatch(command)
    assert out.getvalue() == "\n  Variables that uniquely identify margins: group season\n"
    assert it.r is result
    assert it.graph["xticks"] == [(2, "2"), (7, "7"), (13, "13")]
    assert it.graph["point_legend"] == [("#808080", "Nine"), ("#000000", "Four")]

    black_ci, gray_ci, black, gray = it.graph["plots"]
    for ci, dot, x, rows in (
        (black_ci, black, [1.7, 6.7, 12.7], [4, 5, 3]),
        (gray_ci, gray, [2.3, 7.3, 13.3], [1, 2, 0]),
    ):
        point = dot["series"][0]
        np.testing.assert_allclose(point["x"], x)
        np.testing.assert_array_equal(ci["x"], point["x"])
        np.testing.assert_array_equal(point["y"], result["b"][0, rows])
        np.testing.assert_array_equal(ci["y1"], result["table"][4, rows])
        np.testing.assert_array_equal(ci["y2"], result["table"][5, rows])
        assert ci["color"] == point["color"]

    graph = it.graph
    duplicate = command.replace('label(4 "Nine")', 'label(3 "Nine")')
    with pytest.raises(Unsupported, match="one printable label"):
        it.dispatch(duplicate)
    assert it.graph is graph
    it.dispatch("margins, at(season=(4 9) group=(2 7 13))")
    with pytest.raises(Unsupported, match="two series"):
        it.dispatch(command)
    assert it.graph is graph


@pytest.mark.parametrize("profiles", ["0", "0/9"])
def test_newest_means_legend_with_factor_shares(expedition, profiles):
    # Census logs 6304880:374–389, 10871675:1652–1669 and 14337749:415–433, 743.
    it, out, *_ = expedition
    it.ds.var("group").data[:] = np.tile([0, 1], 120)
    it.dispatch("logit passed i.group hours rain")
    reset(out)
    it.dispatch(f"margins, at((mean) group hours=({profiles}) rain=-2)")
    lines = out.getvalue().splitlines()
    assert lines[1] == "Adjusted predictions".ljust(59) + "Number of obs = 240"
    assert lines[2:5] == ["Model VCE: OIM", "", "Expression: Pr(passed), predict()"]
    if profiles == "0":
        assert lines[5:10] == [
            "At: 0.group = .5 (mean)",
            "    1.group = .5 (mean)",
            "    hours   =  0",
            "    rain    = -2",
            "",
        ]
    else:
        assert lines[5:10] == [
            "1._at:  0.group = .5 (mean)",
            "        1.group = .5 (mean)",
            "        hours   =  0",
            "        rain    = -2",
            "2._at:  0.group = .5 (mean)",
        ]
        assert lines[41:46] == [
            "10._at: 0.group = .5 (mean)",
            "        1.group = .5 (mean)",
            "        hours   =  9",
            "        rain    = -2",
            "",
        ]
    assert "             |     Margin   std. err.      z    P>|z|     [95% conf. interval]" in lines


def test_multiple_at_profiles_refuse_interaction_heading_without_a_witness(expedition):
    it, out, *_ = expedition
    it.dispatch("regress distance i.group i.season hours rain")
    it.r = saved = {"sentinel": 1}
    fit = it.e
    reset(out)
    with pytest.raises(Unsupported, match="multiple at.*factor interaction"):
        it.dispatch("margins group#season, at(hours=(0 1)) post")
    assert out.getvalue() == ""
    assert it.r is saved and it.e is fit


@pytest.mark.parametrize("command", [
    "margins hours", "margins i.season", "margins group, at(season=1)", "margins group, at(group=1)",
    "margins group, at(hours)", "margins group, at((mean))", "margins group, at(hours==1)",
    "margins group, at(hours=(0(0)4))", "margins group, at(hours=(1e999))",
    "margins group, at(hours=0 hours=1)", "margins group, at(hours=0) at(hours=1)",
    "margins group, atmeans(on)", "margins group, predict(xb)", "margins group, expression(xb())",
    "margins group, over(group)", "margins group, vce(unconditional)", "margins group, noestimcheck",
    "margins group, asbalanced", "margins group, dydx(hours) at(hours=0)",
])
def test_refusals_do_not_publish_results(expedition, command):
    it, out, *_ = expedition
    it.dispatch("logit passed i.group##c.hours rain")
    fit = it.e
    it.r = original_r = {"sentinel": 1}
    reset(out)
    with pytest.raises(Unsupported):
        it.dispatch(command)
    assert out.getvalue() == ""
    assert it.e is fit and it.r is original_r


def test_sample_and_fit_guards(expedition):
    it, out, *_ = expedition
    it.dispatch("regress distance i.group hours rain")
    fit = it.e
    fit["wtype"] = "aweight"
    with pytest.raises(Unsupported, match="weighted fit"):
        it.dispatch("margins group")
    del fit["wtype"]
    it.dispatch("replace hours = 42 in 1")
    reset(out)
    with pytest.raises(Unsupported, match="regressors changed"):
        it.dispatch("margins group")
    assert out.getvalue() == ""
    it.ds.take_rows(np.arange(it.ds.N)[::-1])
    with pytest.raises(Unsupported, match="original estimation sample"):
        it.dispatch("margins group")


def test_marginlist_factors_count_as_fixed_for_the_title(expedition):
    # Census log 11582836 l.2395-2398: a model of marginlist factors only prints Adjusted predictions.
    it, out, *_ = expedition
    it.dispatch("regress distance i.group##i.season")
    reset(out)
    it.dispatch("margins group#season")
    assert out.getvalue().splitlines()[1].startswith("Adjusted predictions ")
    it.dispatch("regress distance i.group hours")
    reset(out)
    it.dispatch("margins group, at(hours=1)")
    assert out.getvalue().splitlines()[1].startswith("Adjusted predictions ")
    it.dispatch("regress distance i.group hours rain")
    reset(out)
    it.dispatch("margins group, at(hours=1)")
    assert out.getvalue().splitlines()[1].startswith("Predictive margins ")


def test_value_labelled_marginlist_factor_refuses(expedition):
    it, out, *_ = expedition
    it.dispatch('label define crew 0 "north" 1 "south"')
    it.dispatch("label values group crew")
    it.dispatch("regress distance i.group hours")
    fit = it.e
    reset(out)
    with pytest.raises(Unsupported, match="value-labelled factor group"):
        it.dispatch("margins group")
    assert out.getvalue() == "" and it.e is fit
