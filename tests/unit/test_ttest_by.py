"""ttest, two groups with by(): a value-labelled group variable and the Combined row merged from the groups.

Invented data only. References are plain Python (left-to-right sums, fractions), written apart from the engine.
The witness blocks (an open case that prints labelled groups) are replayed in the private log-derived tests."""
import io
import math
import os
import re
import struct
import sys
from fractions import Fraction

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "engine"))

from ose import commands  # noqa: E402,F401
from ose.dataset import Dataset, Variable  # noqa: E402
from ose.errors import Unsupported  # noqa: E402
from ose.interp import Interp  # noqa: E402

# ---- reference ---------------------------------------------------------------------------------------------------

def moments(vals):
    """n, mean and sum of squared deviations, plain doubles, left to right."""
    s = 0.0
    for v in vals:
        s += v
    m = s / len(vals)
    q = 0.0
    for v in vals:
        d = v - m
        q += d * d
    return len(vals), m, q


def merged(*groups):
    """Pooled n, mean, sd from the groups' own moments (not a pass over the pooled values)."""
    parts = [moments(g) for g in groups]
    n = sum(k for k, _, _ in parts)
    m = sum(k * mg for k, mg, _ in parts) / n
    q = sum(qg + k * (mg - m) * (mg - m) for k, mg, qg in parts)
    return n, m, math.sqrt(q / (n - 1))


def exact_sd(vals):
    """sd of the pooled values in exact rational arithmetic, correctly rounded once at the end."""
    f = [Fraction(v) for v in vals]
    m = sum(f) / len(f)
    var = sum((v - m) ** 2 for v in f) / (len(f) - 1)
    # integer square root at 200 bits, then back to a double
    scaled = (var.numerator << 400) // var.denominator
    return float(Fraction(math.isqrt(scaled), 1 << 200))


# ---- the engine ---------------------------------------------------------------------------------------------------

def run(values, groups, labels=None, vlname="", cmd="ttest y, by(g)"):
    out = io.StringIO()
    it = Interp(out=out)
    it.ds = Dataset([Variable("y", "double", np.asarray(values, dtype=np.float64)),
                     Variable("g", "double", np.asarray(groups, dtype=np.float64), vlabel=vlname)],
                    value_labels=labels or {})
    it.dispatch(cmd)
    return it, out.getvalue()


def cells(text):
    """{first-column text: [cells after the bar]} for the table rows."""
    rows = {}
    for ln in text.splitlines():
        m = re.match(r"\s*(\S+) \|\s*(.*\S)\s*$", ln)
        if m and not ln.startswith("   Group"):
            rows[m.group(1)] = m.group(2).split()
    return rows


# ---- labelled groups ----------------------------------------------------------------------------------------------

def test_labelled_text_is_the_integer_text_with_the_label_in_the_column():
    vals, grp = [1.5, 2, 4, 7, 9.25, 3], [0, 0, 0, 1, 1, 1]
    _, plain = run(vals, grp)
    _, lab = run(vals, grp, {"v": {0: "low", 1: "hi"}}, "v")
    p, q = plain.splitlines(), lab.splitlines()
    assert len(p) == len(q)
    for x, y in zip(p, q):
        if "diff = mean" in x:  # the 78-column right edge is kept: only the words differ
            assert (x.replace("mean(0) - mean(1)", "mean(low) - mean(hi)").split() == y.split() and len(x) == len(y) == 78)
        else:
            assert x.replace("       0 |", "     low |").replace("       1 |", "      hi |") == y


def test_a_label_of_exactly_the_column_width_prints():
    _, text = run([1, 2, 5, 6, 8], [0, 0, 1, 1, 1], {"v": {0: "12345678", 1: "x"}}, "v")
    assert "12345678 |" in text and "mean(12345678) - mean(x)" in text


def test_a_label_wider_than_the_column_is_refused_not_cut():
    with pytest.raises(Unsupported, match="wider than 8"):
        run([1, 2, 5, 6, 8], [0, 0, 1, 1, 1], {"v": {0: "123456789", 1: "x"}}, "v")


def test_a_level_without_a_label_is_refused():
    with pytest.raises(Unsupported, match="without a value label"):
        run([1, 2, 5, 6, 8], [0, 0, 1, 1, 1], {"v": {0: "low"}}, "v")


def test_a_value_label_name_with_no_table_in_the_data_is_refused():
    with pytest.raises(Unsupported, match="not in the data"):
        run([1, 2, 5, 6, 8], [0, 0, 1, 1, 1], {"other": {0: "low", 1: "hi"}}, "v")


@pytest.mark.parametrize("bad", ["", "café", "a\tb"])
def test_an_empty_non_ascii_or_control_label_is_refused(bad):
    with pytest.raises(Unsupported):
        run([1, 2, 5, 6, 8], [0, 0, 1, 1, 1], {"v": {0: bad, 1: "hi"}}, "v")


def test_labels_of_levels_outside_the_sample_do_not_matter():
    # levels 5 and 7 carry labels (one too long), 0 and 1 are the groups; only the observed levels are read
    labels = {"v": {0: "low", 1: "hi", 5: "far too long a label", 7: "z"}}
    _, text = run([1, 2, 5, 6, 8, 9], [0, 0, 1, 1, 1, 7], labels, "v", "ttest y if g<2, by(g)")
    assert "     low |" in text and "      hi |" in text


def test_a_label_text_is_not_read_for_meaning():
    # swapping which level carries which text swaps the rows and the diff sign; nothing keys on the words
    vals, grp = [1, 2, 3, 10, 11, 12], [0, 0, 0, 1, 1, 1]
    _, a = run(vals, grp, {"v": {0: "lo", 1: "up"}}, "v")
    _, b = run(vals, grp, {"v": {0: "up", 1: "lo"}}, "v")
    assert a.splitlines()[5].split("|")[1] == b.splitlines()[5].split("|")[1]
    assert "mean(%s) - mean(%s)" % ("lo", "up") in a and "mean(%s) - mean(%s)" % ("up", "lo") in b


def test_an_unlabelled_group_variable_is_unchanged():
    _, text = run([1, 3, 2, 6], [0, 0, 1, 1])
    assert "       0 |" in text and "mean(0) - mean(1)" in text



def test_on_ordinary_data_the_merge_moves_only_bits_below_the_printed_digits():
    rng = np.random.default_rng(29597)
    for n0, n1 in ((37, 52), (5, 400), (230, 1513), (2, 2)):
        x0, x1 = rng.normal(3, 2, n0), rng.normal(5, 3, n1)
        it, _ = run(np.concatenate([x0, x1]), [0] * n0 + [1] * n1)
        ref = exact_sd([float(v) for v in np.concatenate([x0, x1])])
        assert abs(it.r["sd"] - ref) <= 1e-13 * ref
        assert it.r["sd"] == pytest.approx(merged(list(x0), list(x1))[2], rel=1e-13)
