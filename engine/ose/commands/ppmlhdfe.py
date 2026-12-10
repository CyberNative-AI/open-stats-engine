"""Quiet PPML with two absorbed effects and two-way clustered inference."""
import re

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.special import xlogy

from .. import fvars as FV, hdfe as H, missing as M
from ..dataset import Variable
from ..errors import StataError, Unsupported
from ..interp import command
from ..syntax import opt_lookup, parse_standard
from .data import row_mask
from .listing import display_option_names
from .regress import cluster_scores

NAME = r"[A-Za-z_][A-Za-z0-9_]*"
# Stored results the package also sets but no open log reads yet. Reading
# one refuses instead of returning a missing value.
UNPINNED_SCALARS = ("ll", "ll_0", "deviance", "chi2", "r2_p", "N_full", "N_clust", "N_clust1",
                    "N_clust2", "df_m", "df_a", "rank", "ic", "converged", "num_singletons",
                    "num_separated", "p", "F", "df_r", "rss", "mss", "r2", "r2_a", "rmse")
UNPINNED_RESULT = "ppmlhdfe stores only b, V, N, d and the sample"
LAGS = re.compile(rf"({NAME})\s+[Ll]\.\(\s*({NAME}(?:\s+{NAME})*)\s*\)")


class WeightedAbsorber(H.Absorber):
    """Use the shared projection sweeps in sqrt(weight)-scaled coordinates."""

    def __init__(self, groups, weights):
        super().__init__(groups)
        self.sqrt_weight = np.sqrt(weights)
        self.counts = [np.bincount(g, weights) for g in groups]

    def _demean(self, A, k):
        group, total = self.groups[k], self.counts[k]
        weighted = self.sqrt_weight[:, None] * A
        means = np.column_stack([np.bincount(group, col) / total for col in weighted.T])
        return A - self.sqrt_weight[:, None] * means[group]

    def residualize(self, matrix):
        root = self.sqrt_weight[:, None]
        residual, _ = self.partial(root * matrix)
        return residual / root


def _sample(ds, depvar, terms, absorb, clusters, allowed):
    mask = FV.complete_cases(ds, [depvar, *FV.variables(terms), *absorb, *clusters], allowed)
    rows = np.flatnonzero(mask)
    y = ds.var(depvar).data[rows].astype(float)
    if not np.isfinite(y).all() or np.any(y < 0):
        raise Unsupported("ppmlhdfe requires a finite nonnegative outcome")
    groups = [H.codes(ds.var(name).data[rows]) for name in absorb]
    while len(rows):
        keep = H.drop_singletons(groups)
        for group in groups:
            keep &= np.bincount(group, weights=y > 0)[group] > 0
        if keep.all():
            return rows, y, groups
        rows, y = rows[keep], y[keep]
        groups = [H.codes(group[keep]) for group in groups]
    raise StataError("no observations", 2000)


def _verify_overlap(x, y, groups):
    # A separating direction must be zero on every positive outcome.
    # First prove this forces all slopes in the direction to be zero.
    positive = y > 0
    restricted = [group[positive] for group in groups]
    if any(len(np.unique(subset)) != int(full.max()) + 1 for full, subset in zip(groups, restricted)):
        raise Unsupported("ppmlhdfe with an absorbed group without positive outcomes")
    positive_x = x[positive]
    residual, _ = H.Absorber(restricted).partial(positive_x)
    # Use the original column norms so numerical residue from an absorbed
    # slope cannot make a collinear positive-outcome design appear identified.
    scale = np.linalg.norm(positive_x, axis=0)
    if np.linalg.matrix_rank(residual / np.maximum(scale, 1e-3), tol=1e-8) < x.shape[1]:
        raise Unsupported("ppmlhdfe cannot certify overlap when positive outcomes leave slopes unidentified")

    # The identified slopes are zero in any separating direction. A zero
    # outcome imposes an ordering between the two FE potentials. A positive
    # outcome imposes equality, represented by edges in both directions.
    # Cycles force equal potentials, so when every connected component is
    # strongly connected there is no direction that strictly separates a row.
    first, second = groups
    shifted = second + int(first.max()) + 1
    source = np.r_[first, shifted[positive]]
    dest = np.r_[shifted, first[positive]]
    nlevels = int(shifted.max()) + 1
    graph = coo_matrix((np.ones(len(source)), (source, dest)), shape=(nlevels, nlevels))
    strong = connected_components(graph, directed=True, connection="strong", return_labels=False)
    if strong != H.components(first, second):
        raise Unsupported("ppmlhdfe with separation across absorbed groups")


def _two_way_covariance(x, partial_x, mu, residual, clusters):
    counts = [int(group.max()) + 1 for group in clusters]
    minimum = min(counts)
    if minimum < 2:
        raise StataError("insufficient observations", 2001)
    scale = np.r_[np.maximum(x.std(axis=0, ddof=1), 1e-3), 1.0]
    design = np.column_stack([partial_x + np.average(x, axis=0, weights=mu), np.ones(len(mu))]) / scale
    bread = np.linalg.inv(design.T @ (mu[:, None] * design))
    joint = np.unique(np.column_stack(clusters), axis=0, return_inverse=True)[1].ravel()
    meats = []
    for group, count in zip([*clusters, joint], [*counts, int(joint.max()) + 1]):
        scores = cluster_scores(design, residual, group, count)
        meats.append(scores.T @ scores)
    covariance = bread @ (meats[0] + meats[1] - meats[2]) @ bread * (minimum / (minimum - 1))
    covariance = (covariance + covariance.T) / 2
    if not np.isfinite(covariance).all():
        raise Unsupported("ppmlhdfe covariance outside the numeric range")
    roots, vectors = np.linalg.eigh(covariance)
    if roots[0] < 0:
        covariance = (vectors * roots.clip(min=0)) @ vectors.T
    return covariance / scale[:, None] / scale


def _fit(y, x, groups, clusters):
    _verify_overlap(x, y, groups)
    previous = np.inf
    eta = np.log((y + y.mean()) / 2)
    scale = np.maximum(x.std(axis=0, ddof=1), 1e-3)
    slopes = x / scale
    converged = False
    for _ in range(100):
        mu = np.exp(eta)
        if not np.isfinite(mu).all() or np.any(mu <= 0):
            break
        z = eta + (y - mu) / mu
        absorber = WeightedAbsorber(groups, mu)
        if not np.isfinite(z).all():
            break
        partial = absorber.residualize(np.column_stack([z, slopes]))
        partial_z, partial_x = partial[:, 0], partial[:, 1:]
        root = absorber.sqrt_weight
        b, _, rank, _ = np.linalg.lstsq(root[:, None] * partial_x, root * partial_z, rcond=None)
        if rank < slopes.shape[1]:
            raise Unsupported("ppmlhdfe with collinear slopes after absorption")
        previous_eta = eta
        eta = (z - partial_z) + partial_x @ b
        mu = np.exp(eta)
        deviance = 2 * np.sum(xlogy(y, y) - y * eta - y + mu)
        if not np.isfinite(deviance) or np.any(mu <= 0):
            break
        if np.isfinite(previous) and abs(previous - deviance) <= 1e-8 * max(abs(previous), 1):
            # Polish the converged working fit to keep saved effects and
            # predictions accurate even when the deviance has rounded flat.
            if np.max(np.abs(eta - previous_eta)) < 1e-8:
                converged = True
                break
        previous = deviance
    if not converged:
        # Our stopping rule is stricter than the package's, so our failure to
        # converge does not say the authors' run failed: refuse, never rc 430.
        raise Unsupported("ppmlhdfe fit not converged under the engine's rule")

    b = b / scale
    effects = eta - x @ b
    constant = np.average(effects, weights=mu)
    partial_x = WeightedAbsorber(groups, mu).residualize(slopes) * scale
    covariance = _two_way_covariance(x, partial_x, mu, y - mu, clusters)
    if not np.isfinite(covariance).all():
        raise Unsupported("ppmlhdfe covariance outside the numeric range")
    return np.r_[b, constant], covariance, effects - constant


@command("ppmlhdfe")
def cmd_ppmlhdfe(it, rest):
    parsed = parse_standard(rest, using=False)
    try:
        options = opt_lookup(parsed.options, "ABsorb() CLuster() D()")
    except StataError as exc:
        raise Unsupported(f"ppmlhdfe option ({exc.msg})") from exc
    match = LAGS.fullmatch(parsed.varlist)
    if (not it.quiet or match is None or any(value is not None for value in (parsed.in_, parsed.weight, parsed.exp))
            or len(display_option_names(parsed.opt_text)) != len(options)):
        raise Unsupported("ppmlhdfe requires a quiet fit with grouped first lags and optional if")

    ds = it.ds
    absorb, clusters = [], []
    for name, variables in (("absorb", absorb), ("cluster", clusters)):
        option = options.get(name)
        words = option.split() if isinstance(option, str) else []
        if len(words) != 2 or any(re.fullmatch(NAME, word) is None for word in words):
            raise Unsupported(f"ppmlhdfe requires two plain variables in {name}()")
        variables.extend(ds.find(word).name for word in words)
        if len(set(variables)) != 2:
            raise Unsupported(f"ppmlhdfe requires two distinct variables in {name}()")
    d_name = options.get("d")
    if "d" in options:
        if not isinstance(d_name, str) or re.fullmatch(NAME, d_name) is None:
            raise Unsupported("ppmlhdfe requires a new variable name in d()")
        if len(d_name) > 32:
            raise StataError(f"{d_name} invalid name", 198)
        if ds.has(d_name):
            raise StataError(f"variable {d_name} already defined", 110)

    depvar = ds.find(match[1])
    if depvar.isstr:
        raise StataError("type mismatch", 109)
    terms = FV.parse(ds, " ".join(f"L.{name}" for name in match[2].split()))
    rows, y, groups = _sample(ds, depvar.name, terms, absorb, clusters, row_mask(it, parsed))
    cols = FV.design(ds, terms, rows)
    x = np.column_stack([col.data for col in cols]).astype(float)
    cl_codes = [H.codes(ds.var(name).data[rows]) for name in clusters]
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            b, covariance, effects = _fit(y, x, groups, cl_codes)
    except (FloatingPointError, np.linalg.LinAlgError) as exc:
        raise Unsupported("ppmlhdfe could not compute a finite identified fit") from exc
    sample = np.zeros(ds.N, dtype=bool)
    sample[rows] = True
    if d_name is not None:
        values = np.full(ds.N, M.SYSMISS)
        values[rows] = effects
        ds.add(Variable(d_name, "double", values))
    it.e = {"cmd": "ppmlhdfe", "depvar": depvar.name, "N": float(len(rows)),
            "vce": "cluster", "vcetype": "Robust", "d": d_name or "",
            "_b": b, "V": covariance, "_cols": cols,
            "_colnames": [col.name for col in cols] + ["_cons"],
            "_sample": sample, "_sample_ds": ds, "_sample_epoch": ds.row_epoch,
            "_unpinned": {name: UNPINNED_RESULT for name in UNPINNED_SCALARS}}
