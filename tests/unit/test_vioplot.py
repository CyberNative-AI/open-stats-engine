"""Grouped violin geometry and the saved-graph export sequence."""
import hashlib
import io
import json
import os
from pathlib import Path
import sys
from xml.etree import ElementTree

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "engine"))

from ose import commands  # noqa: E402,F401
from ose.commands import graph as G  # noqa: E402
from ose.commands.vioplot import ranges  # noqa: E402
from ose.dataset import Dataset, Variable  # noqa: E402
from ose.errors import StataError, Unsupported  # noqa: E402
from ose.interp import Interp  # noqa: E402
from ose.kde import epanechnikov_kde  # noqa: E402
from ose.missing import SYSMISS  # noqa: E402


@pytest.fixture(scope="module")
def open_data():
    manifest = ROOT / "tests/cases/open/dv-EX9SDT-Main_Paper.json"
    entry = next(f for f in json.loads(manifest.read_text())["files"] if f["path"].endswith("/Data_Clean.dta"))
    cache = Path(os.environ.get("OSE_CACHE", Path.home() / ".cache/open-stats-engine"))
    path = cache / "dataverse" / (str(entry["file_id"]) + ".orig")
    if not path.is_file():
        pytest.skip("open data is not in the cache")
    assert hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"]
    return path


# CC0 archive in the manifest. Expected KDE values use the stated formula
# evaluated independently with statistics.stdev and math.fsum.
@pytest.mark.parametrize("variable,index,landmarks,expected", [
    ("FT_InParty", 0, (60, 75, 85, 25, 100),
     (4.5123289289866, -4.5123289289866, 104.51232892899,
      0.00093980264597492, 0.0082042858524247, 0.023018704415184)),
    ("FT_InParty", 1, (60, 70, 80, 30, 100),
     (3.586267243715, -3.586267243715, 103.58626724371,
      0.0017878670439734, 0.0079280723492965, 0.02299618274495)),
    ("FT_OutParty", 0, (5, 25, 40, 0, 92),
     (5.2949787000883, -5.2949787000883, 105.29497870009,
      0.014938986490929, 0.010802923521539, 0.0014301740933457)),
    ("FT_OutParty", 1, (0, 10, 25, 0, 60),
     (4.2170848816085, -4.2170848816085, 99.217084881608,
      0.016636890669237, 0.0067961390219555, 0.00023418289337341)),
])
def test_open_panel_landmarks_and_kde(open_data, variable, index, landmarks, expected):
    out = io.StringIO()
    it = Interp(out=out)
    it.dispatch(f'quietly use "{open_data}"')
    it.dispatch(f"vioplot {variable}, over(Democrat)")
    assert out.getvalue() == ""
    panel = it.graph["violins"][index]
    q1, median, q3, lower, upper = landmarks
    assert panel["box"] == [q1, q3]
    assert panel["median"] == median
    assert panel["whisker"] == [lower, upper]
    sample = it.ds.var(variable).data[it.ds.var("Democrat").data == index]
    bandwidth, grid, density = epanechnikov_kde(sample, q3 - q1, points=50)
    assert len(grid) == len(panel["grid"]) == len(panel["width"]) == 50
    assert (bandwidth, grid[0], grid[-1], *density[[9, 24, 38]]) == pytest.approx(expected, rel=1e-11)
    np.testing.assert_allclose(panel["grid"], grid)
    assert min(panel["width"]) == 0 and max(panel["width"]) == 0.3


def session(directory, *, groups=2, yshift=0):
    it = Interp(cwd=str(directory), out=io.StringIO())
    # Put the larger level first. The missing rows belong to neither sample.
    levels = np.arange(groups, 0, -1).repeat(4)
    values = np.tile([0., 1., 2., 4.], groups) + yshift
    it.ds = Dataset([Variable("value", "double", np.r_[values, SYSMISS, 99.]),
                     Variable("group", "double", np.r_[levels, 1., SYSMISS]),
                     Variable("text", "str1", np.array(["g"] * (len(values) + 2), dtype=object))])
    return it


def test_saved_panels_share_both_limits_in_a_fresh_session(tmp_path):
    (tmp_path / "Figures").mkdir()
    first = session(tmp_path)
    first.dispatch('vioplot value, over(group) xlabel(1 "East" 2 "West", nogrid) ytitle(Index) '
                   'xscale(noline) density(color(gs8)) bar(color(black)) line(color(black)) '
                   'title("Sample one") ylabel(0(2)6)')
    first.dispatch('graph save "figures/first panel.gph", replace')
    second = session(tmp_path, groups=3, yshift=10)
    second.dispatch('vioplot value, over(group) yscale(off) ytitle("") title("Sample two")')
    second.dispatch("graph save figures/second.gph, replace")
    assert (tmp_path / "Figures" / "first panel.gph").is_file()
    out = io.StringIO()
    it = Interp(cwd=str(tmp_path), out=out)
    it.dispatch('graph combine "figures/first panel.gph" figures/second.gph, xcommon ycommon imargin(0 0) note()')
    assert out.getvalue() == ""
    x2, y2 = ranges(second.graph)
    _, y1 = ranges(first.graph)
    assert it.graph["xlim"] == x2 and it.graph["ylim"] == (y1[0], y2[1])
    assert it.graph["no_inner_margin"]
    first_axis = G._layout(it.graph["children"][0], it.graph["xlim"], it.graph["ylim"])
    combined = G._layout(it.graph)
    np.testing.assert_allclose(combined[0][1], [(x / 2, y) for x, y in first_axis[0][1]])
    assert len([shape for shape in combined if shape[0] == "fill"]) == 5
    assert len([shape for shape in combined if shape[0] == "vtext"]) == 1
    for kind in ("svg", "eps"):
        it.dispatch(f"graph export figures/combined.{kind}")
    svg = ElementTree.parse(tmp_path / "Figures" / "combined.svg")
    assert [len(p.attrib["points"].split()) for p in svg.findall("svg:polygon", {"svg": G.SVG_NS[1:-1]})] == [100] * 5
    assert (tmp_path / "Figures" / "combined.eps").read_bytes().startswith(b"%!PS-Adobe")


def test_earlier_svg_save_can_still_be_displayed_and_combined(tmp_path):
    it = session(tmp_path)
    it.dispatch('histogram value, freq title("A & B")')
    it.dispatch("graph save legacy.gph")
    # Existing saves lack metadata. Load in another session with no named graphs.
    other = Interp(cwd=str(tmp_path), out=io.StringIO())
    other.dispatch("graph combine legacy.gph")
    other.dispatch("graph export result.svg")
    tree = ElementTree.parse(tmp_path / "result.svg")
    assert "A & B" in "".join(tree.getroot().itertext())
    assert tree.findall(".//{*}rect")


def test_default_title_uses_the_whole_variable_label(tmp_path):
    it = session(tmp_path)
    it.dispatch('label variable value "Rate, annual"')
    it.dispatch("vioplot value, over(group)")
    it.dispatch("graph save labelled.gph")
    it.dispatch("graph combine labelled.gph")
    assert any(shape[0] == "vtext" and shape[-1] == "Rate, annual" for shape in G._layout(it.graph))


@pytest.mark.parametrize("command,suffix", [("save", "gph"), ("export", "svg")])
def test_graph_writes_keep_authored_map_directory_spelling(tmp_path, command, suffix):
    it = session(tmp_path)
    it.dispatch("vioplot value, over(group)")
    package = tmp_path / "package"
    (package / "Figures").mkdir(parents=True)
    it.path_maps = [(("q:", "project"), package)]
    with pytest.raises(StataError) as err:
        it.dispatch(f'graph {command} "Q:/project/figures/report.{suffix}"')
    assert err.value.rc == 603
    it.dispatch(f'graph {command} "Q:/project/Figures/report.{suffix}"')
    assert (package / "Figures" / f"report.{suffix}").is_file()


@pytest.mark.parametrize("limit", ["GPH_BYTE_LIMIT", "GPH_DRAW_LIMIT"])
def test_combine_limits_apply_to_all_saved_panels(tmp_path, monkeypatch, limit):
    it = session(tmp_path)
    it.dispatch("vioplot value, over(group)")
    it.dispatch("graph save panel.gph")
    current = it.graph
    size = ((tmp_path / "panel.gph").stat().st_size if limit == "GPH_BYTE_LIMIT"
            else G._drawing_cost(G._layout(current)))
    monkeypatch.setattr(G, limit, size * 2 - 1)
    with pytest.raises(Unsupported, match="byte limit|drawing is too large"):
        it.dispatch("graph combine panel.gph panel.gph")
    assert it.graph is current
    it.dispatch("graph combine panel.gph")
    assert it.graph["kind"] == "combine"


def test_saved_violin_validates_the_envelope_and_escapes_visible_text(tmp_path):
    it = session(tmp_path)
    it.dispatch('vioplot value, over(group) title("Interval ]]> & note")')
    it.dispatch("graph save panel.gph")
    it.dispatch("graph combine panel.gph")
    it.dispatch("graph export result.svg")
    tree = ElementTree.parse(tmp_path / "result.svg")
    assert "Interval ]]> & note" in "".join(tree.getroot().itertext())
    saved = (tmp_path / "panel.gph").read_bytes()
    marked, end, _ = saved.partition(b"</metadata>")
    state = marked[marked.index(b"<metadata "):] + end
    (tmp_path / "duplicate.gph").write_bytes(saved.removesuffix(b"</svg>") + state + b"</svg>")
    current = it.graph
    with pytest.raises(Unsupported, match="could not read"):
        it.dispatch("graph combine duplicate.gph")
    assert it.graph is current


def test_tick_sequence_is_bounded_at_the_numeric_limits():
    assert G._ticks(0.0, 5e-324) == [0.0, 5e-324]
    assert len(G._ticks(1e200, np.nextafter(1e200, np.inf))) <= 7
    assert all(np.isfinite(G._ticks(1.4e308, 1.79e308)))


def test_saved_graph_open_checks_the_descriptor(tmp_path):
    (tmp_path / "directory.gph").mkdir()
    it = session(tmp_path)
    it.dispatch("vioplot value, over(group)")
    current = it.graph
    with pytest.raises(Unsupported, match="regular saved graph file"):
        it.dispatch("graph combine directory.gph")
    assert it.graph is current and it.graphs["Graph"] is current


@pytest.mark.parametrize("limit", ["panels", "depth", "raster", "coordinates"])
def test_combine_keeps_previous_graph_when_preflight_refuses(tmp_path, monkeypatch, limit):
    it = session(tmp_path)
    it.dispatch("vioplot value, over(group)")
    it.dispatch("graph save panel.gph")
    it.dispatch("graph combine Graph, name(named)")
    current = it.graph
    if limit == "panels":
        monkeypatch.setattr(G, "GPH_PANEL_LIMIT", 3)
        message = "panel layout"
    elif limit == "depth":
        monkeypatch.setattr(G, "GPH_DEPTH_LIMIT", 1)
        message = "panel layout"
    elif limit == "raster":
        monkeypatch.setattr(G.figure, "RASTER_WORK_LIMIT", 100)
        message = "raster drawing"
    else:
        from ose.commands import vioplot
        monkeypatch.setattr(vioplot, "layout", lambda *args: [("dot", float("nan"), 1., None, None)])
        message = "coordinate outside"
    with pytest.raises(Unsupported, match=message):
        it.dispatch("graph combine named panel.gph, name(named)")
    assert it.graph is current and it.graphs["named"] is current


@pytest.mark.parametrize("suffix", [
    "legend(off)", "xlabel(1 \"One\", grid)", "density(color(black) lwidth(2))", "yscale(reverse)",
])
def test_unwitnessed_options_are_refused(tmp_path, suffix):
    it = session(tmp_path)
    with pytest.raises(Unsupported, match="vioplot"):
        it.dispatch(f"vioplot value, over(group) {suffix}")
    assert getattr(it, "graph", None) is None


@pytest.mark.parametrize("args", [
    "value if value > 0, over(group)", "value in 1/4, over(group)",
    "value [fw=group], over(group)", "value, over(text)",
])
def test_unwitnessed_sample_forms_are_refused(tmp_path, args):
    with pytest.raises(Unsupported, match="vioplot"):
        session(tmp_path).dispatch(f"vioplot {args}")


def test_combine_refuses_foreign_invalid_and_missing_files_and_holes(tmp_path):
    it = session(tmp_path)
    it.dispatch("vioplot value, over(group)")
    current = it.graph
    (tmp_path / "foreign.gph").write_bytes(b"foreign graph")
    (tmp_path / "broken.gph").write_bytes(G.GPH_HEADER + b"<svg invalid")
    for name in ("foreign.gph", "broken.gph", "Graph, holes(1)"):
        with pytest.raises(Unsupported, match="graph combine"):
            it.dispatch(f"graph combine {name}")
    with pytest.raises(StataError, match="not found") as err:
        it.dispatch("graph combine absent.gph")
    assert err.value.rc == 601 and it.graph is current


def test_sized_text_is_scaled_in_panels_and_charged_for_raster_work():
    # Bottom-title lines carry a size; a combined cell scales it with the
    # smaller axis factor, and the raster budget charges larger glyphs more.
    assert G._scale(("text", 10, 20, "a", "c", 8), 0, 0, 0.5, 0.25)[5] == 2
    used = []
    for size in (8, 16):
        budget = G.figure._RasterBudget(G.W_PT, G.H_PT)
        budget.text(0, 0, "abc", "l", size=size)
        used.append(G.figure.RASTER_WORK_LIMIT - budget.remaining)
    assert used[1] > used[0] > 0
