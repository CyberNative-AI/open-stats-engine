"""Weighted fixed-effect projections for the analytic-weight reghdfe path."""

import numpy as np

from ..hdfe import Absorber


class AnalyticAbsorber(Absorber):
    """Use the existing conjugate-gradient solver in sqrt(weight) coordinates.

    A group indicator in this space has entries sqrt(weight) for its members.
    Each demeaning step subtracts the orthogonal projection onto these
    indicators. Products of weighted residualized columns then use the usual
    Euclidean inner product.
    """

    def __init__(self, groups, weights, root_weights):
        self.groups = groups
        self.root_weights = root_weights
        self.totals = [np.bincount(group, weights) for group in groups]

    def _demean(self, A, k):
        groups, totals = self.groups[k], self.totals[k]
        out = np.empty_like(A)
        for j in range(A.shape[1]):
            values = A[:, j]
            averages = np.bincount(groups, values * self.root_weights) / totals
            out[:, j] = values - self.root_weights * averages[groups]
        return out
