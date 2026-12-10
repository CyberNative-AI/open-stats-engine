"""Report duplicate groups or keep their first rows, using the layouts in open logs."""
import numpy as np

from ..errors import Unsupported
from ..interp import command
from ..syntax import parse_standard

ORDER_REASON = "row order after duplicates drop is not settled by any open log"


def group_ids(variables):
    """One integer per row; equal ids mean equal values in every variable (each missing code is its own value)."""
    ids = np.zeros(len(variables[0].data), dtype=np.int64)
    for var in variables:
        values = var.data.astype(str) if var.isstr else var.data
        codes = np.unique(values, return_inverse=True)[1].reshape(-1).astype(np.int64)
        _, ids = np.unique(ids * (codes.max() + 1) + codes, return_inverse=True)
        ids = ids.reshape(-1).astype(np.int64)
    return ids


def first_rows(variables):
    """Boolean mask of the first row of each distinct combination, in the current row order."""
    ids = group_ids(variables)
    keep = np.zeros(len(ids), dtype=bool)
    keep[np.unique(ids, return_index=True)[1]] = True
    return keep


def kept_row_matters(keys, all_variables):
    """True when some group of equal keys holds rows that differ in another variable, so which row is first counts."""
    key_ids = group_ids(keys)
    row_ids = group_ids(all_variables)
    return len(np.unique(row_ids)) != len(np.unique(key_ids))


def heading(it, text, subcommand):
    line = "Duplicates in terms of " + text
    if len(line) > it.linesize() - 1:
        raise Unsupported(f"duplicates {subcommand} heading longer than the line")
    return line


def drop_all_variables(it, parsed):
    """`duplicates drop` alone. Only the answer an open log shows is built: no row is a duplicate."""
    ds = it.ds
    if parsed.opt_text.strip() or parsed.options:
        raise Unsupported("duplicates drop without a varlist, with an option")
    if not ds.N or not ds.vars:
        raise Unsupported("duplicates drop with no observations")
    if not first_rows(ds.vars).all():
        raise Unsupported("duplicates drop without a varlist, deleting rows: no open log shows the layout")
    for line in ("", "Duplicates in terms of all variables", "", "(0 observations are duplicates)"):
        it.print(line)
    ds.order_unsettled = ORDER_REASON


def report(it, variables, names):
    group_sizes = np.bincount(group_ids(variables))
    if not it.quiet:
        title = heading(it, " ".join(names), "report")
        border = "-" * 38
        if len(border) >= it.linesize():
            raise Unsupported("duplicates report table wider than the line")

        sizes, group_counts = np.unique(group_sizes, return_counts=True)
        it.print("")
        it.print(title)
        it.print("")
        it.print(border)
        it.print("   copies | observations       surplus")
        it.print("----------+---------------------------")
        for copies, count in zip(sizes, group_counts):
            observations = copies * count
            it.print(f"{copies:9d} | {observations:12d} {observations - count:13d}")
        it.print(border)
    it.r = {"N": float(it.ds.N), "unique_value": float(len(group_sizes))}


@command("duplicates")
def cmd_duplicates(it, rest):
    parts = rest.split(maxsplit=1)
    word = parts[0] if parts else ""
    if word not in {"drop", "report"}:
        raise Unsupported(f"duplicates {word}".rstrip())
    tail = parts[1] if len(parts) == 2 else ""
    parsed = parse_standard(tail, using=False)
    if parsed.if_ is not None or parsed.in_ is not None or parsed.weight or parsed.exp is not None:
        raise Unsupported(f"duplicates {word} with if, in, a weight or an expression")
    names = parsed.varlist.split()
    if word == "report":
        if not names or parsed.opt_text.strip() or parsed.options:
            raise Unsupported("duplicates report requires a varlist and accepts no options")
    else:
        if not names:
            return drop_all_variables(it, parsed)
        if set(parsed.options) != {"force"} or parsed.options["force"] is not True or parsed.opt_text.strip() != "force":
            raise Unsupported("duplicates drop without force, or with another option")
    ds = it.ds
    if any(not ds.has(name) for name in names):
        ds.expand_varlist(names)
        raise Unsupported(f"duplicates {word} varlist other than full variable names")
    if len(set(names)) != len(names):
        raise Unsupported(f"duplicates {word} with a repeated variable")
    if not ds.N:
        raise Unsupported(f"duplicates {word} with no observations")

    variables = [ds.var(name) for name in names]
    if word == "report":
        return report(it, variables, names)

    keep = first_rows(variables)
    deleted = int((~keep).sum())
    if deleted and ds.order_unsettled and kept_row_matters(variables, ds.vars):
        ds.require_row_order("duplicates drop, force (the first row of a group whose rows differ is kept)")
    if not it.quiet:
        if deleted < 2:
            raise Unsupported("duplicates drop deleting fewer than two observations: no open log shows the message")
        lines = ["", heading(it, " ".join(names), "drop"), "", f"({deleted:,} observations deleted)"]
        for line in lines:
            it.print(line)
    if deleted:
        ds.keep_rows(keep)
    ds.sortedby = []
    ds.order_unsettled = ORDER_REASON
