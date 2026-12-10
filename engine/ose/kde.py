"""Unweighted one-dimensional kernel density estimation."""
import math

import numpy as np

from .errors import Unsupported


def epanechnikov_kde(sample, iqr, *, points):
    """Return bandwidth, an equally spaced grid, and the estimated density."""
    if len(sample) < 2 or iqr <= 0:
        raise Unsupported("Epanechnikov KDE needs a positive bandwidth")
    with np.errstate(over="ignore", invalid="ignore"):
        bandwidth = 0.9 * min(float(np.std(sample, ddof=1)), iqr / 1.349) / len(sample) ** 0.2
    lo, hi = float(np.min(sample)) - bandwidth, float(np.max(sample)) + bandwidth
    if bandwidth <= 0 or not math.isfinite(hi - lo):
        raise Unsupported("Epanechnikov KDE bandwidth or grid outside the numeric range")
    grid = np.linspace(lo, hi, points)
    support = math.sqrt(5) * bandwidth
    density = []
    for value in grid:
        with np.errstate(over="ignore"):
            # Clipping to the support before squaring also keeps remote values finite.
            u = np.minimum(np.abs(sample - value), support) / support
        density.append((1.0 - u * u).mean() * (0.75 / support))
    density = np.asarray(density)
    if not np.all(np.isfinite(density)):
        raise Unsupported("Epanechnikov density outside the numeric range")
    return bandwidth, grid, density
