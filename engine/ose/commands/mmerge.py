"""`mmerge key using FILE`: the add-on merge on one key, with its printed table.

Built from the author log of one open case (AZEOHU, four calls). Only that shape runs; any option, a second
key, a unique master key, master rows with no using row, and a type clash on a shared variable raise
`Unsupported` before the data change, because the table lines for them were never witnessed.
The join itself reuses `combine.py` (`_read`, `_pair_rows`, `_merge_column`, `_metadata`, `_result`).
"""
import ntpath

import numpy as np

from .. import missing as M
from ..dataset import Variable, fits
from ..errors import StataError, Unsupported
from ..interp import command
from ..syntax import find_keyword, split_top, unquote
from .combine import _merge_column, _metadata, _pair_rows, _read, _result

MERGE = "_merge"
WIDE = "-" * 79
SPLIT = "-" * 21 + "+" + "-" * 57
INNER = "  " + "-" * 19 + "+" + "-" * 57
RESULT_RULE = " " * 9 + "-" * 12 + "+" + "-" * 57
# Match codes with a witnessed line, keyed by code. Code 1 (master only) was never printed in the log.
TEXT = {-1: "obs matchvar==missing in master data", 2: "obs only in using data",
        3: "obs both in master and using data"}


def _key_missing(var):
    return M.is_missing(var.data)


@command("mmerge", 6)
def cmd_mmerge(it, rest):
    main, options = split_top(rest)
    if options is not None and options.strip():
        raise Unsupported("mmerge options")
    pos = find_keyword(main, "using")
    if pos < 0:
        raise StataError("using required", 100)
    keys = main[:pos].split()
    using_name = unquote(main[pos + 5:].strip())
    if len(keys) != 1:
        raise Unsupported("mmerge needs exactly one match variable here")
    if not using_name.endswith(".dta") or " " in using_name:
        raise Unsupported("mmerge using list or a file name without .dta")

    master = it.ds
    # A `_merge` left by an earlier call is replaced; the table does not count it in the master's variables.
    if master.has(MERGE):
        master = master.copy()
        master.drop_vars([MERGE])
    using = _read(it, using_name)
    key = master.find(keys[0], abbrev=False).name
    left = master.find(key, abbrev=False)
    right = using.find(key, abbrev=False)
    if left.isstr or right.isstr:
        raise Unsupported("mmerge on a string match variable")

    lkey, rkey = left.data, right.data
    if _key_missing(right).any():
        raise Unsupported("mmerge: using file with a missing match value")
    if len(set(rkey.tolist())) != len(rkey):
        raise Unsupported("mmerge: using file does not identify observations")
    present = ~_key_missing(left)
    if len(set(lkey[present].tolist())) == int(present.sum()) and int((~present).sum()) <= 1:
        raise Unsupported("mmerge with a master that identifies observations")
    in_using = np.isin(lkey, rkey) & present
    if (present & ~in_using).any():
        raise Unsupported("mmerge: master observations with no using match")

    shared = [v.name for v in using.vars if v.name != key and master.has(v.name)]
    for name in shared:
        if master.find(name, abbrev=False).type != using.find(name, abbrev=False).type:
            raise Unsupported("mmerge: shared variable with different storage types")
    left_keys = [(0 if p else 1, float(k) if p else 0.0) for k, p in zip(lkey.tolist(), present.tolist())]
    right_keys = [(0, float(k)) for k in rkey.tolist()]
    mi, ui = _pair_rows(left_keys, right_keys, True)
    codes = np.where(mi < 0, 2, np.where(~np.append(present, True)[mi], -1, 3))
    # Rows past the master are the using-only rows; mi is -1 there. Master rows with a missing key have ui == -1.

    left_vars = {v.name: v for v in master.vars}
    right_vars = {v.name: v for v in using.vars}
    messages = []
    columns = [
        _merge_column(left_vars.get(name), right_vars.get(name), (mi, ui), False, False, codes, messages, False)
        for name in (left_vars | right_vars)
    ]
    shown = {v.name: v for v in columns}[key]
    if shown.type != left.type:
        # The key keeps the master's storage type; the logs print no widening notice.
        if not fits(np.where(M.is_missing(shown.data), 0, shown.data), left.type) and left.type not in ("float", "double"):
            raise Unsupported("mmerge: using-only key values do not fit the master's storage type")
        shown.type = left.type
        shown.format = left.format
    labels, chars = _metadata(master, [using], {v.name for v in columns}, {})
    columns.append(Variable(MERGE, "byte", codes.astype(float), label="", vlabel=""))
    result = _result(master, columns, len(codes), labels, chars, sources=[using])
    result.sortedby = []
    shown_name = ntpath.basename(it.ds.filename)
    it.ds = result
    n_vars = len(result.vars) + 1  # the logs count the match variable twice in the result total

    def row(label, value):
        it.print(f"{label:>20} | {value}")

    it.print()
    it.print(WIDE)
    it.print("merge specs          |")
    it.print("       matching type | auto")
    it.print("  mv's on match vars | none")
    it.print("  unmatched obs from | both")
    it.print(SPLIT)
    it.print(f"  master        file | {shown_name}")
    row("obs", f"{master.N:>6}")
    row("vars", f"{len(master.vars):>6}")
    row("match vars", f"{key}  (not a key)")
    it.print(INNER)
    it.print(f"  using         file | {using_name}")
    row("obs", f"{using.N:>6}")
    row("vars", f"{len(using.vars):>6}")
    row("match vars", f"{key}  (key)")
    if shared:
        it.print(INNER)
        row("common vars", " ".join(shared))
    it.print(SPLIT)
    it.print(f"variable {key} does not uniquely identify observations in the master data")
    it.print(f"result{'':<10}file | {shown_name}")
    row("obs", f"{len(codes):>6}")
    row("vars", f"{n_vars:>6}  (including {MERGE})")
    it.print(RESULT_RULE)
    first = True
    for code in sorted(TEXT):
        count = int((codes == code).sum())
        if not count:
            continue
        head = f"{MERGE:>20}" if first else " " * 20
        first = False
        it.print(f"{head} |{count:>7}  {TEXT[code]:<38}{f'(code=={code})':>10}")
    it.print(WIDE)
