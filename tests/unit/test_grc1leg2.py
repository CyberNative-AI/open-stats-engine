"""Saved-panel and shared-legend integration through the command dispatcher."""
import io
from pathlib import Path

import numpy as np
import pytest

from ose.commands import graph
from ose.dataset import Dataset, Variable
from ose.errors import StataError, Unsupported
from ose.interp import Interp


def panel(it, letter, first):
    it.ds = Dataset([
        Variable("arm", "byte", np.repeat([0., 1.], 10)),
        Variable("response", "byte", np.array([0.] * first + [1.] * (10 - first) + [1.] * 10)),
    ])
    it.dispatch('catplot arm response, recast(bar) percent(arm) asyvar '
                'bar(1, color(black) fintensity(inten80)) bar(2, color(gray) fintensity(inten80)) '
                'ylabel(0(25)100, labcolor(gray)) yscale(range(0 100.1) lc(gray)) ytitle("") '
                f'title("{letter}") var1opts(label(labsize(small) labcolor(gray)) '
                f'relabel(1 "{letter}_key1" 2 "{letter}_key2")) '
                'var2opts(label(labsize(small) labcolor(gray)) relabel(1 "Left" 2 "Right")) legend(cols(2))')
    it.dispatch(f'graph save "g_{letter.lower()}"')


def session(path):
    return Interp(cwd=str(path), out=io.StringIO())


def rect_bounds(shape):
    if shape[0] == "rect":
        _, x, y, w, h, fill, _ = shape
        return x, y, w, h, fill
    if shape[0] == "fill":
        xs, ys = zip(*shape[1])
        return min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys), shape[2]
    return None


def test_shared_legend_from_saved_panels_in_row_major_order(tmp_path):
    it = session(tmp_path)
    for i, letter in enumerate("ABCD", 1):
        panel(it, letter, i)
    assert all(b'ose-catplot-1' in path.read_bytes() for path in tmp_path.glob("*.gph"))
    # A redraw must use the on-disk state even after every named panel is gone.
    it.dispatch("graph drop _all")
    it.transcript.seek(0)
    it.transcript.truncate(0)
    names = '"g_a" "g_b" "g_c" "g_d"'
    it.dispatch(f'grc1leg2 {names}, r(2) legend("g_d") labsize(vsmall)')
    combined = it.graph
    it.dispatch(f'grc1leg2 {names}, rows(2) legendfrom("g_d") labsize(vsmall)')
    assert it.graph == combined
    assert it.transcript.getvalue().splitlines() == ["-grc1leg2- working..."] * 2
    assert (combined["rows"], combined["cols"]) == (2, 2)
    assert combined["legend"] == combined["children"][3]["legend"]
    assert combined["legend"] is not combined["children"][3]["legend"]

    shapes = graph._layout(combined)
    text = [s for s in shapes if s[0] == "text"]
    labels = [s for s in text if "_key" in s[3]]
    assert [s[3] for s in labels] == ["D_key1", "D_key2"]
    assert labels[0][1] < labels[1][1] and labels[0][2] == labels[1][2]
    assert labels[0][2] < min(s[2] for s in text if "_key" not in s[3])
    titles = sorted((s for s in text if s[3] in tuple("ABCD")), key=lambda s: (-s[2], s[1]))
    assert [s[3] for s in titles] == list("ABCD")
    assert titles[0][2] == titles[1][2] > titles[2][2] == titles[3][2]
    assert titles[0][1] == titles[2][1] < titles[1][1] == titles[3][1]

    width, height = graph._canvas_size(combined)
    fill = combined["legend"]["keys"][0]["fill"]
    bars = [bounds for s in shapes if (bounds := rect_bounds(s)) and bounds[4] == fill]
    assert len([bar for bar in bars if bar[1] <= labels[0][2] + 2]) == 1
    bars = [bar for bar in bars if bar[1] > labels[0][2] + 2]
    measured = []
    for row in range(2):
        for col in range(2):
            cell = sorted(bar for bar in bars if (bar[0] >= width / 2) == bool(col)
                          and (bar[1] < height / 2) == bool(row))
            assert len(cell) == 2
            measured.append(100 * cell[0][3] / sum(bar[3] for bar in cell))
    assert measured == pytest.approx([10, 20, 30, 40])

    it.dispatch(f'grc1leg2 {names}, r(2) legend("g_d")')
    normal_size = graph._layout(it.graph)
    assert {s[3]: s[5:] for s in normal_size if s[0] == "text" and "_key" in s[3]} != {
        s[3]: s[5:] for s in labels
    }
    assert {s[3]: s[5:] for s in normal_size if s[0] == "text" and "_key" not in s[3]} == {
        s[3]: s[5:] for s in text if "_key" not in s[3]
    }


@pytest.mark.parametrize(("tail", "error", "message"), [
    ('"g_a", holes(1)', Unsupported, "grc1leg2 option holes"),
    ('"g_a", position(3)', Unsupported, "position"),
    ('"g_a", scheme(s2color)', Unsupported, "scheme"),
    ('"g_a", r(1.5)', StataError, "invalid rows"),
    ('"g_a", ysize(nan)', StataError, "invalid ysize"),
    ('"g_*"', StataError, "wildcards"),
    ('"g_a", legend("absent")', StataError, "-absent- not found in graph name list"),
    ('"foreign"', Unsupported, "written by graph save"),
    ('g_a', Unsupported, "requires quoted"),
    ('"plain"', Unsupported, "requires saved catplot panel state"),
    ('"g_a" "g_a.gph"', StataError, "duplicate names"),
    ('"dir/g_a.gph"', Unsupported, "local saved graph filenames"),
    ('"../g_a"', Unsupported, "local saved graph filenames"),
    ('"/g_a.gph"', Unsupported, "local saved graph filenames"),
])
def test_refused_inputs_leave_graphs_and_output_untouched(tmp_path, tail, error, message):
    it = session(tmp_path)
    panel(it, "A", 1)
    (tmp_path / "foreign.gph").write_bytes(b"foreign graph")
    it.dispatch("histogram response")
    it.dispatch("graph save plain")
    current, stored, output = it.graph, dict(it.graphs), it.transcript.getvalue()
    with pytest.raises(error, match=message) as caught:
        it.dispatch(f"grc1leg2 {tail}")
    if error is StataError:
        assert caught.value.rc == 198
    assert it.graph is current and it.graphs == stored and it.transcript.getvalue() == output


def test_save_provenance_and_quoted_combine_lookup(tmp_path):
    maker = session(tmp_path)
    panel(maker, "A", 1)
    maker.dispatch("histogram response, title(Memory)")
    maker.dispatch("graph copy g_a")
    maker.dispatch("graph combine g_a")
    assert maker.graph["children"][0]["title"] == "Memory"
    maker.dispatch('graph combine "g_a", rows(1)')
    assert maker.graph["children"][0]["title"] == "A"
    other = session(tmp_path)
    with pytest.raises(Unsupported, match="saved earlier in this run"):
        other.dispatch('grc1leg2 "g_a"')
    saved = tmp_path / "g_a.gph"
    saved.write_bytes(saved.read_bytes().replace(b"A_key1", b"Z_key1"))
    with pytest.raises(Unsupported, match="saved earlier in this run"):
        maker.dispatch('grc1leg2 "g_a"')


def test_export_uses_finished_canvas(tmp_path):
    it = session(tmp_path)
    panel(it, "A", 1)
    it.dispatch('grc1leg2 "g_a", ysize(5) xsize(6) scheme(plotplain)')
    assert graph._canvas_size(it.graph) == (432, 360)
    it.dispatch('graph export "combined.pdf", replace')
    assert b"/MediaBox [0 0 432 360]" in Path(tmp_path, "combined.pdf").read_bytes()
    assert it.transcript.getvalue().splitlines()[-1] == "file combined.pdf saved as PDF format"
