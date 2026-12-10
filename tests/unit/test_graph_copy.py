"""Named snapshots of invented graphs, including drop and reuse."""

import io
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "engine"))

from ose import commands  # noqa: E402,F401
from ose.errors import Unsupported  # noqa: E402
from ose.interp import Interp  # noqa: E402


def draw_first(it):
    it.dispatch("set obs 6")
    it.dispatch("generate x = _n")
    it.dispatch('histogram x, frequency bin(2) title("Before")')


def test_copies_survive_a_new_current_plot_and_names_can_be_reused():
    out = io.StringIO()
    it = Interp(out=out)
    draw_first(it)
    original = it.graph
    before_copy = out.getvalue()
    it.dispatch("graph copy first_panel")
    assert out.getvalue() == before_copy
    assert it.graph is original
    snapshot = it.graphs["first_panel"]
    assert not np.shares_memory(snapshot["edges"], original["edges"])
    assert not np.shares_memory(snapshot["heights"], original["heights"])

    it.dispatch("replace x = x * x")
    it.dispatch('histogram x, frequency bin(3) title("After")')
    current = it.graph
    before_copy = out.getvalue()
    it.dispatch("graph copy second_panel")
    first, second = (it.graphs[name] for name in ("first_panel", "second_panel"))
    assert (first["title"], second["title"]) == ("Before", "After")
    np.testing.assert_allclose(first["edges"], [1, 3.5, 6])
    np.testing.assert_array_equal(first["heights"], [3, 3])
    np.testing.assert_array_equal(second["heights"], [3, 1, 2])

    it.dispatch("graph drop first_panel second_panel")
    assert "first_panel" not in it.graphs
    assert "second_panel" not in it.graphs
    assert it.graph is current
    it.dispatch("graph copy first_panel")
    assert it.graphs["first_panel"]["title"] == "After"
    assert out.getvalue() == before_copy


@pytest.mark.parametrize("command", [
    "graph copy first_panel",
    "graph copy missing_panel other_panel",
])
def test_unwitnessed_forms_leave_existing_copies_intact(command):
    """Copying onto an occupied name without replace, or from a name never stored, is refused."""
    it = Interp()
    draw_first(it)
    it.dispatch("graph copy first_panel")
    original = it.graphs.copy()
    with pytest.raises(Unsupported):
        it.dispatch(command)
    assert it.graphs.keys() == original.keys()
    assert all(it.graphs[name] is graph for name, graph in original.items())


def test_copy_requires_a_current_graph_in_this_session():
    it = Interp()
    draw_first(it)
    it.dispatch("graph copy first_panel")

    fresh = Interp()
    with pytest.raises(Unsupported):
        fresh.dispatch("graph copy first_panel")
    assert not getattr(fresh, "graphs", {})
