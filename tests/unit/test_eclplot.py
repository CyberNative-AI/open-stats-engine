"""Exercise the eclplot translator through interpreter dispatch and graph export."""

from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine"))
from ose.errors import StataError, Unsupported  # noqa: E402
from ose.interp import Interp  # noqa: E402


@pytest.fixture
def session(tmp_path):
    source = tmp_path / "data.do"
    source.write_text(
        "quietly input b lo hi x\n"
        ".2 .02 .31 1\n"
        "-.1 -.28 .05 -2\n"
        ". . . .\n"
        ".45 .21 .80 2\n"
        "0 . . 0\n"
        "-.12 -.12 .15 -1\n"
        "end\n"
    )
    it = Interp(cwd=str(tmp_path))
    it.run_file(source)
    return it


def test_defaults_plot_intervals_below_estimates(session):
    session.exec_line("eclplot b lo hi x")
    assert session.graph is session.graphs["Graph"]
    intervals, estimates = session.graph["plots"]
    assert (intervals["type"], estimates["type"]) == ("rcap", "scatter")
    assert intervals["ynames"] == ["hi", "lo"]
    assert intervals["x"].tolist() == [-2, -1, 1, 2]
    assert intervals["y1"].tolist() == pytest.approx([.05, .15, .31, .80])
    assert intervals["y2"].tolist() == pytest.approx([-.28, -.12, .02, .21])
    assert estimates["series"][0]["x"].tolist() == [1, -2, 2, 0, -1]


def test_connected_skips_missing_rows_and_uses_standard_exports(session, tmp_path):
    session.exec_line("sort x")
    session.exec_line('eclplot b lo hi x, eplot(connected) estopts(mc(gs5) lc(gs5)) '
                      'ciopts(lc(gs5)) xlabel(-2(1)2, angle(30)) ylabel(, angle(0)) '
                      'title("Invented, estimates") legend(off) name(example)')
    assert session.graph is session.graphs["example"]
    assert session.graph["title"] == "Invented, estimates"
    intervals, estimates = session.graph["plots"]
    assert intervals["type"] == "rcap"
    assert estimates["type"] == "connected"
    [(x, y)] = estimates["series"][0]["segs"]
    assert x.tolist() == [-2, -1, 0, 1, 2]
    assert y.tolist() == pytest.approx([-.1, -.12, 0, .2, .45])

    session.exec_line('graph export "example.svg", replace')
    session.exec_line('graph export "example.pdf", as(pdf) replace fontface("Times New Roman")')
    session.exec_line('graph export "comparison.svg", replace')
    assert (tmp_path / "example.pdf").read_bytes().startswith(b"%PDF-")
    assert (tmp_path / "example.svg").read_bytes() == (tmp_path / "comparison.svg").read_bytes()


def test_qualifiers_and_layer_options_apply_to_both_series(session):
    session.exec_line("eclplot b-x if x == 2 | x <= 0 in 2/5, "
                      "rplottype(ra) ciopts(sort) eplottype(li) estopts(sort)")
    intervals, estimates = session.graph["plots"]
    assert (intervals["type"], estimates["type"]) == ("rarea", "line")
    assert intervals["x"].tolist() == [-2, 2]
    [(x, y)] = estimates["series"][0]["segs"]
    assert x.tolist() == [-2, 0, 2]
    assert y.tolist() == pytest.approx([-.1, 0, .45])


def test_caps_are_in_front_of_bars(session):
    session.exec_line("eclplot b lo hi x, eplot(bar) estopts(base(-1) barwidth(.5))")
    bars, intervals = session.graph["plots"]
    assert (bars["type"], intervals["type"]) == ("bar", "rcap")
    assert bars["base"] == -1
    assert bars["barwidth"] == .5


@pytest.mark.parametrize(("options", "option"), [
    ("horizontal", "horizontal"),
    ("eplot(spike)", "eplot"),
    ("rplot(rspike)", "rplot"),
    ("addplot(scatter b x)", "addplot"),
    ("plot(scatter b x)", "plot"),
    ("by(x)", "by"),
    ("supby(x)", "supby"),
    ("estopts(horizontal)", "horizontal"),
    ("ciopts(recast(rarea))", "recast"),
])
def test_unsupported_option_leaves_current_graph_intact(session, options, option):
    session.exec_line("twoway scatter b x")
    previous = session.graph
    with pytest.raises(Unsupported, match=option):
        session.exec_line(f"eclplot b lo hi x, {options}")
    assert session.graph is session.graphs["Graph"] is previous


def test_requires_four_variables(session):
    with pytest.raises(StataError, match="four variables"):
        session.exec_line("eclplot b lo x")


@pytest.mark.parametrize("options", ["eplot(connected) estopts(lc(gs5))", "eplot(line)", "rplot(rarea)"])
def test_path_through_unsorted_x_is_refused(session, options):
    # Whether eclplot orders unsorted rows is not witnessed; a zigzag path would be a guess.
    session.exec_line("twoway scatter b x")
    previous = session.graph
    with pytest.raises(Unsupported, match="not in ascending order"):
        session.exec_line(f"eclplot b lo hi x, {options}")
    assert session.graph is previous


def test_path_through_sorted_x_is_drawn(session):
    session.exec_line("sort x")
    session.exec_line("eclplot b lo hi x, eplot(line) rplot(rarea)")
    area, line = session.graph["plots"]
    assert area["x"].tolist() == [-2, -1, 1, 2]
    [(x, _)] = line["series"][0]["segs"]
    assert x.tolist() == [-2, -1, 0, 1, 2]
