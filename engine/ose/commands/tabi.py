"""`tabi`: the immediate two-way table, in the one form an open log shows (a 2x2 table, no options).

EX9SDT Appendix (Dataverse log 10871675) has six `tabi a b\\c d` calls. Each prints the two-way table of a
`row` by `col` variable with values 1 and 2, then Fisher's exact test, two-sided and one-sided. Record:
docs/estimators/tabi.md.
"""
import re

import numpy as np
from scipy.stats import fisher_exact

from ..dataset import Dataset, Variable
from ..errors import StataError, Unsupported
from ..interp import command
from ..syntax import parse_standard, split_top
from .tab import twoway_cmd

MAX_TOTAL = 10 ** 6  # the table is built from expanded rows; a larger total is in no log


def _counts(text):
    rows = [r.split() for r in text.split("\\")]
    if any(not r for r in rows):
        raise StataError("invalid syntax", 198)
    if any(not re.fullmatch(r"[0-9]+", c) for r in rows for c in r):
        raise Unsupported("tabi: a cell that is not a nonnegative integer (not yet seen in a log)")
    if len({len(r) for r in rows}) != 1:
        raise StataError("invalid syntax", 198)
    return np.array([[int(c) for c in r] for r in rows], dtype=np.int64)


def fisher_2x2(cnt):
    """Two-sided p: total probability of the tables, margins fixed, no more likely than the one observed.
    One-sided p: the tail in the direction of the observed top-left cell (six of six open-log tables)."""
    n = int(cnt.sum())
    expected = cnt[0].sum() * cnt[:, 0].sum()
    if int(cnt[0, 0]) * n == int(expected):
        raise Unsupported("tabi: top-left cell exactly at its expectation (one-sided direction not seen in a log)")
    two = float(fisher_exact(cnt)[1])
    side = "greater" if int(cnt[0, 0]) * n > int(expected) else "less"
    one = float(fisher_exact(cnt, alternative=side)[1])
    return min(two, 1.0), min(one, 1.0)


@command("tabi", 4)
def cmd_tabi(it, rest):
    body, options = split_top(rest)
    if options is not None:
        raise Unsupported("tabi with options (only the default output is seen in a log)")
    cnt = _counts(body)
    if cnt.shape != (2, 2):
        raise Unsupported("tabi: a table other than 2x2 (default statistics not seen in a log)")
    if (cnt.sum(axis=0) == 0).any() or (cnt.sum(axis=1) == 0).any():
        raise Unsupported("tabi: a row or column with no count (layout not seen in a log)")
    total = int(cnt.sum())
    if total > MAX_TOTAL:
        raise Unsupported("tabi: total above 1,000,000 (not seen in a log)")
    p_two, p_one = fisher_2x2(cnt)
    r_idx, c_idx = np.indices(cnt.shape)
    rows = np.repeat(r_idx.ravel() + 1, cnt.ravel()).astype(np.float64)
    cols = np.repeat(c_idx.ravel() + 1, cnt.ravel()).astype(np.float64)
    saved = it.ds
    it.ds = Dataset([Variable("row", "double", rows), Variable("col", "double", cols)])
    try:
        twoway_cmd(it, parse_standard("row col", using=False), {}, ["row", "col"])
    finally:
        it.ds = saved
    it.print(f"{'Fisher' + chr(39) + 's exact':>25} ={p_two:>22.3f}")
    it.print(f"{'1-sided Fisher' + chr(39) + 's exact':>25} ={p_one:>22.3f}")
    it.print("")
    it.r.update({"p_exact": p_two, "p1_exact": p_one})
