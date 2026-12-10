"""gsort missing-value placement.

[D] gsort (r19): missing values "are placed last within arrangements, regardless of the
direction of the sort"; mfirst "specifies that missing values be placed first in
descending orderings rather than last". The order of . against .a-.z inside a descending
key is not documented, so a sort whose rows depend on it is refused.
"""
import io
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine"))

from ose import commands  # noqa: F401
from ose import missing as M
from ose.errors import StataError, Unsupported
from ose.interp import Interp

MISS = {".": M.SYSMISS, **{"." + k: v for k, v in M.EXT.items()}}


def frame(tmp_path, **cols):
    it = Interp(cwd=str(tmp_path), out=io.StringIO())
    n = len(next(iter(cols.values())))
    it.dispatch(f"set obs {n}")
    it.dispatch("gen id = _n")
    for name, vals in cols.items():
        if name.startswith("s"):  # string column
            it.dispatch(f'gen str9 {name} = ""')
            for i, v in enumerate(vals, 1):
                it.dispatch(f'replace {name} = "{v}" in {i}')
        else:
            it.dispatch(f"gen double {name} = .")
            for i, v in enumerate(vals, 1):
                it.dispatch(f"replace {name} = {v} in {i}")
    return it


def col(it, name):
    return [M.CODE_OF.get(x, x) if x >= M.SYSMISS else x for x in it.ds.var(name).data.tolist()]


def ids(it):
    return [int(x) for x in it.ds.var("id").data]


# x for ids 1..7; the 1s (ids 1, 7) and 0s (ids 2, 6) are ties.
X = ["1", "0", "0.1", ".", "0.5", "0", "1"]


def test_descending_default_puts_missing_last(tmp_path):
    it = frame(tmp_path, x=X)
    it.dispatch("gsort -x")
    assert col(it, "x") == [1, 1, 0.5, 0.1, 0, 0, "."]
    assert ids(it) == [1, 7, 5, 3, 2, 6, 4]  # ties keep incoming order


def test_descending_mfirst_puts_missing_first(tmp_path):
    it = frame(tmp_path, x=X)
    it.dispatch("gsort -x, mfirst")
    assert col(it, "x") == [".", 1, 1, 0.5, 0.1, 0, 0]
    assert ids(it) == [4, 1, 7, 5, 3, 2, 6]


@pytest.mark.parametrize("opts", ["", ", mfirst"])
def test_ascending_unchanged_and_matches_sort(tmp_path, opts):
    a = frame(tmp_path, x=X + [".b", ".a"])
    b = frame(tmp_path, x=X + [".b", ".a"])
    a.dispatch("gsort x" + opts)
    b.dispatch("sort x")
    assert col(a, "x") == [0, 0, 0.1, 0.5, 1, 1, ".", ".a", ".b"]
    assert ids(a) == ids(b)


@pytest.mark.parametrize("opts, want", [("", [1, 0.5, ".a"]), (", mfirst", [".a", 1, 0.5])])
def test_one_extended_missing_kind(tmp_path, opts, want):
    it = frame(tmp_path, x=["0.5", ".a", "1"])
    it.dispatch("gsort -x" + opts)
    assert col(it, "x") == want


@pytest.mark.parametrize("opts", ["", ", mfirst"])
def test_mixed_missing_kinds_in_one_descending_group_refuse(tmp_path, opts):
    # {1, 0, 0.1, ., .a, 0.5, 0, 1}: the descending report that opened this rule
    it = frame(tmp_path, x=["1", "0", "0.1", ".", ".a", "0.5", "0", "1"])
    before = ids(it)
    with pytest.raises(Unsupported, match=r"different missing values"):
        it.dispatch("gsort -x" + opts)
    assert ids(it) == before  # refused before any row moves


def test_mixed_missing_kinds_separated_by_prior_key_are_sorted(tmp_path):
    it = frame(tmp_path, g=["1", "2", "1", "2"], x=[".", "3", "5", ".a"])
    it.dispatch("gsort g -x")
    assert col(it, "g") == [1, 1, 2, 2]
    assert col(it, "x") == [5, ".", 3, ".a"]


def test_multi_key_precedence_and_missing_in_secondary(tmp_path):
    it = frame(tmp_path, g=["2", "1", "2", "1", "2"], x=[".", "4", "9", ".", "7"])
    it.dispatch("gsort -g -x")
    assert col(it, "g") == [2, 2, 2, 1, 1]
    assert col(it, "x") == [9, 7, ".", 4, "."]
    it.dispatch("gsort -g -x, mfirst")
    assert col(it, "x") == [".", 9, 7, ".", 4]


def test_missing_in_primary_descending_with_ascending_secondary(tmp_path):
    it = frame(tmp_path, x=[".", "2", ".", "2"], y=["4", "3", "1", "1"])
    it.dispatch("gsort -x y")
    assert col(it, "x") == [2, 2, ".", "."]
    assert col(it, "y") == [1, 3, 1, 4]


def test_tied_missing_rows_mark_unsettled_order(tmp_path):
    # WV2UYI shape: several "." rows that differ elsewhere; the tie guard still applies.
    it = frame(tmp_path, x=["3", ".", "1", "."])
    it.dispatch("gsort -x")
    assert col(it, "x") == [3, 1, ".", "."]
    assert it.ds.order_unsettled
    with pytest.raises(Unsupported, match="_n reads row order"):
        it.dispatch("generate row = _n")


def test_unique_descending_key_with_one_missing_settles_order(tmp_path):
    it = frame(tmp_path, x=["3", ".", "1"])
    it.dispatch("sort id")
    it.dispatch("gsort -x")
    assert it.ds.order_unsettled is None
    it.dispatch("generate row = _n")


def test_descending_string_keeps_empty_last(tmp_path):
    it = frame(tmp_path, s=["b", "", "c", "a"])
    it.dispatch("gsort -s")
    assert it.ds.var("s").data.tolist() == ["c", "b", "a", ""]


def test_mfirst_on_descending_string_with_empty_refuses(tmp_path):
    it = frame(tmp_path, s=["b", "", "c"])
    with pytest.raises(Unsupported, match="empty string"):
        it.dispatch("gsort -s, mfirst")


def test_generate_refuses_instead_of_being_dropped(tmp_path):
    it = frame(tmp_path, x=X)
    with pytest.raises(Unsupported, match=r"gsort generate\(\)"):
        it.dispatch("gsort -x, gen(revx)")
    assert "revx" not in [v.name for v in it.ds.vars]


def test_unknown_option_is_an_error(tmp_path):
    it = frame(tmp_path, x=X)
    with pytest.raises(StataError, match="option stable not allowed"):
        it.dispatch("gsort -x, stable")


@pytest.mark.parametrize("cmd", ["gsort - x", "gsort -  x"])
def test_detached_sign_binds_to_next_name(tmp_path, cmd):
    # Exposure: WV2UYI descriptives_paper.do l.530 writes the sign apart from the name.
    it = frame(tmp_path, x=X)
    it.dispatch(cmd)
    assert col(it, "x") == [1, 1, 0.5, 0.1, 0, 0, "."]


def test_dash_between_names_is_descending_not_a_range(tmp_path):
    it = frame(tmp_path, g=["1", "2", "1", "2"], x=["1", "2", "3", "4"])
    it.dispatch("gsort g-x")
    assert col(it, "g") == [1, 1, 2, 2]
    assert col(it, "x") == [3, 1, 4, 2]


@pytest.mark.parametrize("cmd", ["gsort -", "gsort x -", "gsort - - x"])
def test_dangling_sign_is_invalid(tmp_path, cmd):
    # The error text and code are not witnessed, so the engine refuses instead of guessing.
    it = frame(tmp_path, x=X)
    with pytest.raises(Unsupported):
        it.dispatch(cmd)


@pytest.mark.parametrize("opt", ["m", "mf", "mfirs", "nomfirst", "nomf"])
def test_unwitnessed_mfirst_spellings_refuse(tmp_path, opt):
    it = frame(tmp_path, x=X)
    with pytest.raises(Unsupported, match="gsort option"):
        it.dispatch(f"gsort -x, {opt}")


def test_gsort_without_names_refuses(tmp_path):
    it = frame(tmp_path, x=X)
    with pytest.raises(Unsupported):
        it.dispatch("gsort")


def test_property_matches_reference_on_random_frames(tmp_path):
    """Reference: Python sorted() with an explicit key per the manual rule, on frames where
    every descending key holds at most one missing kind per group (so the order is defined)."""
    rng = np.random.default_rng(7)
    ran = 0
    for trial in range(200):
        n = int(rng.integers(1, 9))
        g = rng.integers(0, 3, n).astype(float)
        x = rng.integers(0, 4, n).astype(float) / 2
        kind = [".", ".a", ".c"][trial % 3]
        x[rng.random(n) < 0.3] = MISS[kind]
        g[rng.random(n) < 0.15] = MISS[".b" if trial % 2 else "."]
        gdesc, mfirst = bool(trial % 4 < 2), bool(trial % 5 < 2)
        it = frame(tmp_path, g=[M.CODE_OF.get(v, repr(float(v))) for v in g], x=[M.CODE_OF.get(v, repr(float(v))) for v in x])
        gm = g >= M.SYSMISS
        if gdesc and len(set(g[gm])) > 1:
            continue  # undefined order; covered by the refusal tests

        def key(i):
            def part(v, desc):
                miss = v >= M.SYSMISS
                if not desc:
                    return (0, v)
                return ((0 if mfirst else 1) if miss else (1 if mfirst else 0), v if miss else -v)
            return part(g[i], gdesc) + part(x[i], True) + (i,)

        want = sorted(range(n), key=key)
        cmd = f"gsort {'-' if gdesc else ''}g -x" + (", mfirst" if mfirst else "")
        it.dispatch(cmd)
        assert ids(it) == [i + 1 for i in want], (trial, cmd, g.tolist(), x.tolist())
        ran += 1
    assert ran >= 150, ran
