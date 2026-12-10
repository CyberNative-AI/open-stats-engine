"""The logit, common-support matching forms documented in docs/estimators/psmatch2.md."""

import numpy as np

from ..dataset import Variable
from ..errors import StataError, Unsupported
from ..interp import command
from ..missing import SYSMISS
from ..syntax import opt_lookup, parse_standard
from .logit import cmd_logit


def _matching_options(p):
    try:
        options = opt_lookup(p.options, "common radius caliper() ties logit noreplacement Neighbor() kernel")
    except StataError as exc:
        raise Unsupported(f"psmatch2 option ({exc.msg})") from exc
    keys = set(options)
    common = {"common", "logit"}
    if keys == common | {"kernel"} and options["kernel"] is True:
        mode, bandwidth, neighbors = "kernel", 0.06, 0
    elif keys == common | {"radius", "caliper", "ties", "noreplacement"}:
        mode, bandwidth, neighbors = "radius", 0.05, 0
    elif keys - {"neighbor"} == common | {"caliper", "ties"}:
        mode, bandwidth, neighbors = "nearest", 0.05, 1
        if "neighbor" in keys:
            if options["neighbor"] not in ("1", "2"):
                raise Unsupported("psmatch2 supports one or two nearest neighbors")
            neighbors = int(options["neighbor"])
    else:
        raise Unsupported("psmatch2 requires a witnessed common-support logit option set")
    arguments = {"caliper", "neighbor"}
    if any(options[key] is not True for key in keys - arguments):
        raise Unsupported("psmatch2 options other than caliper() and neighbor() take no arguments")
    if "caliper" in keys:
        try:
            bandwidth = float(options["caliper"])
        except (TypeError, ValueError):
            raise Unsupported("psmatch2 caliper() that is not a numeric literal") from None
        if not 0 < bandwidth < 1:
            raise Unsupported("psmatch2 caliper() outside (0, 1)")
    return mode, bandwidth, neighbors


def match_weights(score, treated, mode, bandwidth, neighbors=0):
    """Return the accumulated weight and common-support status for each fitted row."""
    controls = np.flatnonzero(~treated)
    if mode == "nearest" and controls.size < neighbors:
        raise Unsupported("psmatch2 with fewer controls than neighbours")
    support = (score >= score[controls].min()) & (score <= score[controls].max())
    weight = np.zeros(len(score))
    for row in np.flatnonzero(treated & support):
        distance = np.abs(score[controls] - score[row])
        if np.any(distance == bandwidth):
            raise Unsupported("psmatch2 with a control exactly at the caliper or bandwidth")
        if mode == "nearest":
            ordered = np.argsort(distance, kind="stable")[:neighbors + 1]
            # What the original does when the caliper excludes a nearest
            # neighbour (support, _weight, counts) is not witnessed.
            if distance[ordered[:neighbors]].max() > bandwidth:
                raise Unsupported("psmatch2 nearest-neighbour matching where the caliper binds")
            candidates = np.flatnonzero(distance < bandwidth)
            ordered = candidates[np.argsort(distance[candidates], kind="stable")]
            if neighbors == 1:
                chosen = ordered[distance[ordered] == distance[ordered[0]]]
            else:
                if ordered.size > 1 and distance[ordered[0]] == distance[ordered[1]]:
                    raise Unsupported("psmatch2 neighbor(2) can count an equidistant control twice")
                if ordered.size > 2 and distance[ordered[1]] == distance[ordered[2]]:
                    raise Unsupported("psmatch2 neighbor(2) with a tie at the second distance")
                chosen = ordered[:2]
            shares = np.ones(len(chosen))
        else:
            chosen = np.flatnonzero(distance <= bandwidth)
            shares = np.ones(len(chosen))
            if mode == "kernel":
                shares -= (distance[chosen] / bandwidth) ** 2
        total = shares.sum()
        if total > 0:
            weight[controls[chosen]] += shares / total
            weight[row] = 1
        else:
            support[row] = False
    return weight, support


@command("psmatch2", 8)
def cmd_psmatch2(it, rest):
    p = parse_standard(rest)
    mode, bandwidth, neighbors = _matching_options(p)
    tokens = p.varlist.split()
    if (p.weight or p.if_ or p.in_ or p.using or p.exp or it.by is not None
            or len(tokens) < 2 or not all(token.isidentifier() for token in tokens)):
        raise Unsupported("psmatch2 requires a treatment and plain covariates on the full dataset")
    ds = it.ds
    treatment = ds.find(tokens[0])
    if treatment.isstr:
        raise StataError("type mismatch", 109)
    names = ("_pscore", "_treated", "_support", "_weight")
    for name in names:
        if ds.has(name):
            raise Unsupported(f"psmatch2 with existing matching variable {name}")
    saved_e, saved_r = it.e, it.r
    try:
        cmd_logit(it, p.varlist + ", nolog", matching=True)
        mask = it.e["_sample"]
        score = it.e.pop("_match_scores")
        treated = treatment.data[mask] == 1
        weight, support = match_weights(score, treated, mode, bandwidth, neighbors)
    except (StataError, Unsupported):
        it.e, it.r = saved_e, saved_r
        raise

    outputs = (score, treated, support, np.where(weight > 0, weight, SYSMISS))
    types = ("double", "byte", "byte", "double")
    for name, kind, fitted in zip(names, types, outputs):
        values = np.full(ds.N, SYSMISS)
        values[mask] = fitted
        ds.add(Variable(name, kind, values))
    # The original also leaves identifier, neighbour and score-difference
    # variables, and its effect on row order is not witnessed. Reading any of
    # them, the full variable list or the row order refuses.
    ds.unbuilt.update(dict.fromkeys(("_id", "_n1", "_nn", "_pdif"), "psmatch2"))
    ds.sortedby = []
    ds.order_unsettled = "psmatch2 leaves a row order no open log settles"
    ds.row_epoch += 1
