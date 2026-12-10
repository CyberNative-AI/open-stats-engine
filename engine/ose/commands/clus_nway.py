"""Two-way component-specific CR1 for clus_nway wrapping reghdfe."""
from itertools import groupby

import numpy as np
from scipy import stats

from .. import fvars as FV
from .. import hdfe as H
from ..errors import StataError, Unsupported
from ..interp import command
from ..syntax import opt_lookup, parse_standard
from ..table import NAMEW, NUMW, abbrev, display_rows, memory_names, print_table
from .estimation import dof_rule, fit_reghdfe
from .regress import cluster_scores


def component_covariance(fit, shown):
    """Sum three individually corrected sandwiches, then repair in coefficient units."""
    n, k = len(fit.rows), len(fit.keepj)
    design = np.column_stack([fit.Xk + fit.xbar, np.ones(n)])
    bread = np.linalg.inv(design.T @ design)
    joint = np.unique(np.column_stack(fit.clusters), axis=0, return_inverse=True)[1].ravel()
    joint_count = int(joint.max()) + 1
    components = []
    absorbed = []
    for codes, count in zip([*fit.clusters, joint], [*fit.counts, joint_count]):
        dof = H.absorbed_dof(fit.groups, codes)
        absorbed.append(dof)
        parameters, _ = dof_rule(dof, n, k)
        if count < 2 or n <= parameters:
            raise StataError("insufficient observations", 2001)
        scores = cluster_scores(design, fit.e, codes, count)
        correction = (count / (count - 1)) * ((n - 1) / (n - parameters))
        components.append((bread @ (scores.T @ scores) @ bread) * correction)

    raw = components[0] + components[1] - components[2]
    raw = (raw + raw.T) / 2
    if not np.isfinite(raw).all():
        raise Unsupported("clus_nway covariance outside the numeric range")
    if np.linalg.eigvalsh(raw)[0] >= 0:
        raise Unsupported("clus_nway with a positive semidefinite raw covariance")

    # Expand the basis before repair so the table can report the actual
    # eigen-reconstruction residue at omitted coefficients.
    shown_positions = {c.name: j for j, c in enumerate(shown)}
    positions = [shown_positions[fit.cols[j].name] for j in fit.keepj] + [len(shown)]
    cov = np.zeros((len(shown) + 1, len(shown) + 1))
    cov[np.ix_(positions, positions)] = raw
    roots, vectors = np.linalg.eigh(cov)
    repaired = (vectors * roots.clip(min=0)) @ vectors.T
    return repaired, positions, absorbed


def _adjusted_r2(fit, absorbed):
    """r2_a with the residual df that the pairwise, second-axis and joint counts share.

    Returns (value, None), or (None, reason) when those counts disagree. The Table 5 CSV
    rules out the first-axis count (it nests the firm effect there and prints the shared
    value), so that count is not one of the candidates.
    """
    n, k = len(fit.rows), len(fit.keepj)
    pairwise = H.absorbed_dof(fit.groups, None)
    df, second_df, joint_df = [
        dof_rule(dof, n, k)[1] for dof in (pairwise, absorbed[1], absorbed[2])
    ]
    if not 0 < df == second_df == joint_df:
        return None, "clus_nway adjusted R-squared (r2_a): residual degrees of freedom disagree or are nonpositive"
    rss = float(fit.e @ fit.e)
    tss = float(np.sum((fit.y - fit.y.mean()) ** 2))
    if not (np.isfinite(rss) and np.isfinite(tss) and tss > 0):
        return None, "clus_nway adjusted R-squared (r2_a) requires finite RSS and positive finite TSS"
    return 1 - (rss / tss) * (n - 1) / df, None


class _Unstored(dict):
    """`_unpinned` for a clus_nway result: an e() name the engine does not store refuses on read.

    The wrapper's own e() list is not witnessed beyond what the Table 5 CSV reads, so a
    missing name must not read as a missing value.
    """

    def __init__(self, readable, reasons):
        super().__init__(reasons)
        self.readable = set(readable)

    def __contains__(self, name):
        return dict.__contains__(self, name) or name not in self.readable

    def __getitem__(self, name):
        if dict.__contains__(self, name):
            return dict.__getitem__(self, name)
        return f"clus_nway stores no e({name}) that a log has witnessed"


def _table_rows(it, fit):
    cols = FV.with_base_levels(it.ds, fit.terms, fit.rows, fit.cols, interactions=True)
    shown, layout = [], []
    for term, members in groupby(cols, key=lambda c: c.term):
        members = list(members)
        comp = term.comps[0]
        labels = it.ds.value_labels.get(it.ds.var(comp.var).vlabel, {}) if comp.factor else {}
        start = len(shown)
        if not term.interaction and comp.factor and labels:
            rows = []
            for j, c in enumerate(members, start):
                label = labels.get(c.levels[0], str(int(c.levels[0])))
                rows.extend([("blank",), ("head", abbrev(comp.var, names=memory_names(it))),
                             ("row", abbrev(label, NAMEW - 1), j, True, True)])
        elif not term.interaction and comp.factor and all(c.omitted or c.base for c in members):
            if any(len(c.name) > NAMEW for c in members):
                raise Unsupported("clus_nway omitted factor name too long for the table")
            rows = [("row", c.name, j, False, False) for j, c in enumerate(members, start)]
        else:
            if not term.interaction and comp.factor and len(members) == 2:
                members = [c for c in members if not c.base]
            rows = []
            for row in display_rows(it, members):
                if row[0] == "row":
                    kind, label, j, indent, labelled = row
                    row = kind, label, j + start, indent, labelled
                elif row[0] == "irow":
                    kind, labels, j = row
                    row = kind, labels, j + start
                rows.append(row)
        if rows and rows[0][0] == "head":
            rows.insert(0, ("blank",))
        for row in rows:
            if row[0] != "blank" or (layout and layout[-1][0] != "blank"):
                layout.append(row)
        # Base levels in this wrapper have numeric output, as do collinear slopes.
        shown.extend(FV.Column(c.name, c.data, c.term, c.levels) if c.base else c for c in members)
    return shown, layout, [c.name for c in cols]


def _small_cluster_warning(it):
    lines = [
        None,
        "",
        "Clustering in the dimension with the smallest number of clusters may be problematic.",
        "",
        "Angrist and Pischke (2009, sec 8.2.3) are skeptical about the reliability",
        "of (1-way) clustered errors when the number of clusters is less than 42.",
        "",
        "Bertrand, Duflo and Mullainathan (QJE 2004, Table VIII) present evidence",
        "that as few as 20 clusters may be sufficient.",
        "",
        "Also see Hansen (2007, JEcts 140, pp. 670-604) and",
        "                (2007, JEcts 141, pp. 597-620).",
        "",
        None,
    ]
    for i, line in enumerate(lines):
        width = min(i + 1, len(lines) - i)
        indent = " " * (7 - width)
        edge = "*" * width
        it.print_wrapped(indent + ("*" * 88 if line is None else f"{edge} {line:<84} {edge}"))


@command("clus_nway", 9)
def cmd_clus_nway(it, rest):
    parts = rest.split(None, 1)
    if len(parts) != 2 or parts[0] != "reghdfe":
        raise Unsupported("clus_nway requires reghdfe")
    p = parse_standard(parts[1], using=False)
    try:
        options = opt_lookup(p.options, "absorb() vce()")
    except StataError as err:
        raise Unsupported(f"clus_nway option ({err.msg})") from err
    if p.weight or p.in_ or p.exp is not None or set(options) != {"absorb", "vce"}:
        raise Unsupported("clus_nway requires absorb() and vce(cluster A B), with optional if")
    absorbs = str(options["absorb"]).split()
    vce = str(options["vce"]).split()
    if len(absorbs) < 2 or len(vce) != 3 or vce[0] != "cluster" or not all(
        token.isidentifier() for token in absorbs + vce[1:]
    ):
        raise Unsupported("clus_nway requires plain absorbed and cluster variables")
    absvars, clvars = ([it.ds.find(token).name for token in tokens] for tokens in (absorbs, vce[1:]))
    if len(set(clvars)) != 2 or len(set(absvars)) != len(absvars):
        raise Unsupported("clus_nway requires distinct cluster and absorbed variables")

    # The wrapper prints no iteration count. Use a tighter projection
    # so cluster scores are computed from a more nearly orthogonal residual.
    fit = fit_reghdfe(it, p, absvars, clvars, notes=False, tolerance=1e-12)
    n, g = len(fit.rows), min(fit.counts)
    if g >= 42:
        raise Unsupported("clus_nway with at least 42 clusters in both dimensions")
    shown, layout, fullnames = _table_rows(it, fit)
    cov, positions, absorbed = component_covariance(fit, shown)
    b = np.zeros(len(shown) + 1)
    b[positions] = np.r_[fit.b, fit.cons]
    se = np.sqrt(np.diag(cov))
    if np.any(se[positions] <= 0):
        raise Unsupported("clus_nway with a degenerate estimable coefficient variance")
    omitted = np.ones(len(b), dtype=bool)
    omitted[positions] = False
    t = np.divide(b, se, out=np.zeros_like(b), where=~omitted)
    df = g - 1
    pval = 2 * stats.t.sf(abs(t), df)
    ci = stats.t.ppf(.975, df) * se
    if any(float(f"{value:.2e}") >= 1e-8 for value in ci[omitted]):
        raise Unsupported("clus_nway omitted-row residue exceeds the witnessed layout")
    rows = list(zip(b, se, t, pval, b - ci, b + ci))
    r2_a, r2_a_reason = _adjusted_r2(fit, absorbed)
    fit_stats = {} if r2_a is None else {"r2_a": r2_a}

    it.print(" -> NOTE: Raw estimated variance matrix was non positive semi-definite.")
    for _ in range(6):
        it.print()
    indent = " " * 49
    it.print(f"{indent}Number of obs     =    {n}")
    it.print(f"{indent}Num clusvars      =    {len(clvars)}")
    it.print(indent + "Num combinations  =    3")
    it.print()
    for name, count in zip(clvars, fit.counts):
        it.print(f"{indent}G({name}) =     {count}")
    it.print(f"Dependent variable: {fit.depvar}")
    it.print(f"(Std. err. adjusted for {g} clusters in __000006)".rjust(NAMEW + NUMW))
    print_table(it, fit.depvar, shown, rows[:-1], rows[-1], "Robust", namew=NAMEW, rows=layout)
    it.print()
    _small_cluster_warning(it)

    names = [c.name for c in shown] + ["_cons"]
    it.e = {"cmd": "clus_nway", "depvar": fit.depvar, "N": float(n), "df_r": float(df),
            "df_m": float(len(fit.keepj)), "N_clust": float(g), "clustvar": "__000006",
            # The CSV lists base levels that the printed table skips, as native reghdfe does.
            "_b": b, "V": cov, "_colnames": names, "_fullnames": fullnames + ["_cons"],
            "_sample": fit.sample, "_sample_epoch": it.ds.row_epoch, "_sample_ds": it.ds,
            **fit_stats}
    readable = {key for key in it.e if not key.startswith("_")} | {"b", "V", "sample"} | set(names)
    it.e["_unpinned"] = _Unstored(readable, {"r2_a": r2_a_reason} if r2_a is None else {})
    it.r = {}
