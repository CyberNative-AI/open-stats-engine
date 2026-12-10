"""Where a starred outreg cell sits in the console display, with invented labels and numbers.

The engine centres the cell text `number+stars`, not the number alone. Two
stars (one open case, eight displays) are witnessed as one column left of an
unstarred cell. One and three stars are not witnessed: the tables below pin the
engine's centring choice, so a first witness shows up as a failing test.
"""
import io
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine"))

from ose import commands  # noqa: E402,F401
from ose.interp import Interp  # noqa: E402

STORE = ('outreg, keep(x) rtitle("{label}") stats(b) noautosumm '
         'store(item) starlevels(8 4 2) starloc(1)')
APPEND = 'outreg, replay(listing) append(item) ctitles("", {title}) store(listing) note("")'
# p-value that earns this many stars under starlevels(8 4 2)
P_FOR_STARS = {0: .5, 1: .05, 2: .03, 3: .01}


def fit(it, depvar, p, b=1.125):
    df = 27
    se = abs(b) / stats.t.isf(p / 2, df)
    it.e = {"cmd": "regress", "vce": "robust", "depvar": depvar, "df_r": df,
            "_colnames": ["x", "_cons"], "_b": np.array([b, 0.0]), "V": np.diag([se ** 2, 1])}


def new_interp(tmp_path):
    return Interp(cwd=str(tmp_path), out=io.StringIO())


def shown(it, call):
    it.transcript.seek(0)
    it.transcript.truncate()
    it.dispatch(call)
    return it.transcript.getvalue().splitlines()


def parts(lines):
    rules = [n for n, line in enumerate(lines) if line.strip() and set(line.strip()) == {"-"}]
    return len(lines[rules[0]]), lines[rules[1] + 1:rules[2]]


def note_display(tmp_path, depvar, stars):
    """First display of a stored table: one row, legend underneath."""
    it = new_interp(tmp_path)
    fit(it, depvar, P_FOR_STARS[stars])
    width, rows = parts(shown(it, STORE.format(label="Sample row")))
    assert len(rows) == 1
    return width, rows[0]


def replay_display(tmp_path, title_length, stars, b=1.125):
    """Append display: an unstarred row, then a row with `stars` stars."""
    it = new_interp(tmp_path)
    append = APPEND.format(title="c" * title_length)
    fit(it, "outcome", P_FOR_STARS[0], b)
    it.dispatch(STORE.format(label="Sample row"))
    it.dispatch(append)
    fit(it, "outcome", P_FOR_STARS[stars], b)
    it.dispatch(STORE.format(label="Second sample"))
    width, rows = parts(shown(it, append))
    assert len(rows) == 2
    return width, rows


# Columns left of the unstarred decimal point, by column title length and stars.
# The replay cell is centred as its own text, so a sign or a second integer digit
# (six characters, "WIDE") flips the parity against a five-character cell ("SHORT").
SHORT, WIDE = 1.125, (-1.125, 12.125)
REPLAY_SHIFT = {
    10: {SHORT: {0: 0, 1: 1, 2: 1, 3: 2}, WIDE: {0: 0, 1: 0, 2: 1, 3: 1}},
    30: {SHORT: {0: 0, 1: 1, 2: 1, 3: 2}, WIDE: {0: 0, 1: 0, 2: 1, 3: 1}},
    31: {SHORT: {0: 0, 1: 0, 2: 1, 3: 1}, WIDE: {0: 0, 1: 1, 2: 1, 3: 2}},
}
NOTE_SHIFT = {
    26: {0: 0, 1: 0, 2: 1, 3: 1},
    27: {0: 0, 1: 1, 2: 1, 3: 2},
}


REPLAY_CASES = [(n, b, shifts) for n, by_size in REPLAY_SHIFT.items()
                for size, shifts in by_size.items()
                for b in ((size,) if size == SHORT else size)]


@pytest.mark.parametrize("stars", [0, 1, 2, 3])
@pytest.mark.parametrize("title_length,b,shifts", REPLAY_CASES)
def test_replay_display_starred_cell_is_centred_with_its_stars(tmp_path, title_length, b, shifts, stars):
    plain_width, (plain, _) = replay_display(tmp_path, title_length, 0, b)
    width, (unstarred, starred) = replay_display(tmp_path, title_length, stars, b)
    assert unstarred == plain
    assert starred.endswith(f"{b:.3f}" + "*" * stars)
    assert plain.index(".") - starred.index(".") == shifts[stars]
    assert width == plain_width
    # The stars hang to the right of the moved number; no padding follows them.
    assert len(starred) == len(unstarred) - shifts[stars] + stars


@pytest.mark.parametrize("stars", [0, 1, 2, 3])
@pytest.mark.parametrize("title_length", sorted(NOTE_SHIFT))
def test_first_display_starred_cell_is_centred_with_its_stars(tmp_path, title_length, stars):
    depvar = "d" * title_length
    plain_width, plain = note_display(tmp_path, depvar, 0)
    width, starred = note_display(tmp_path, depvar, stars)
    assert starred.endswith("1.125" + "*" * stars)
    assert plain.index(".") - starred.index(".") == NOTE_SHIFT[title_length][stars]
    assert width == plain_width
