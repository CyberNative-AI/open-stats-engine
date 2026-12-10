"""Independent reference for `areg`: least squares with one explicit indicator per absorbed category.

Shares no code with engine/ose (numpy only). It does not use the within transformation: it fits
y = X b + D a by `np.linalg.lstsq` on the full matrix [X, D] (D holds one 0/1 column per category), takes the
constant as the grand mean of y less the grand mean of X times b, and writes its own sandwich estimators. A column
of X that the others (with the indicators) explain is dropped by a pivoted rank test written here.

The two small-sample conventions for the absorbed categories are both written:
  counted    (the one NNRVNC's log prints): the categories count among the fitted parameters, so the residual
             degrees of freedom are N - K - G, the robust factor is N / (N - K - G) and the cluster factor is
             C / (C - 1) * (N - 1) / (N - K - G);
  uncounted  the categories do not count (one constant only): N - K - 1, N / (N - K - 1) and
             C / (C - 1) * (N - 1) / (N - K - 1).
K is the number of kept regressors, G the number of absorbed categories, C the number of clusters.
"""
import numpy as np
from scipy import stats

RANK_TOL = 1e-9


def kept_columns(x, dummies):
    """Greedy rank test, in column order: a column is kept when it adds rank to [dummies, kept columns]."""
    basis = dummies.copy()
    keep = []
    for j in range(x.shape[1]):
        trial = np.column_stack([basis, x[:, j]])
        scale = max(np.linalg.norm(x[:, j]), 1e-300)
        resid = x[:, j] - basis @ np.linalg.lstsq(basis, x[:, j], rcond=None)[0]
        if np.linalg.norm(resid) > RANK_TOL * scale:
            keep.append(j)
            basis = trial
    return keep


def reference(x, y, absorbed, cluster=None, convention="counted"):
    """x: N x K candidate regressors; y: N; absorbed: category label per row; cluster: label per row or None."""
    n = len(y)
    cats = np.unique(absorbed)
    dummies = (absorbed[:, None] == cats[None, :]).astype(float)
    keep = kept_columns(x, dummies)
    xk = x[:, keep]
    k, g = len(keep), len(cats)
    full = np.column_stack([xk, dummies])
    theta = np.linalg.lstsq(full, y, rcond=None)[0]
    resid = y - full @ theta
    b = theta[:k]
    cons = float(y.mean() - xk.mean(axis=0) @ b)
    # The constant is the share-weighted mean of the category effects: sum_g (n_g / N) a_g = mean(y) - mean(x) b,
    # so in the full-model coefficients it has weight zero on the slopes and n_g / N on category g.
    weights = np.r_[np.zeros(k), dummies.mean(axis=0)]
    bread = np.linalg.inv(full.T @ full)
    scores = full * resid[:, None]
    if cluster is None:
        meat = scores.T @ scores
    else:
        labels = np.unique(cluster)
        sums = np.array([scores[cluster == c].sum(axis=0) for c in labels])
        meat = sums.T @ sums
    df_counted = n - k - g
    df_uncounted = n - k - 1
    df = df_counted if convention == "counted" else df_uncounted
    if cluster is None:
        factor = n / df
        df_t = df
    else:
        c = len(labels)
        factor = c / (c - 1) * (n - 1) / df
        df_t = c - 1
    cov_theta = factor * bread @ meat @ bread
    v_slopes = cov_theta[:k, :k]
    se = np.sqrt(np.r_[np.diag(v_slopes), weights @ cov_theta @ weights])
    try:
        f_stat = float(b @ np.linalg.solve(v_slopes, b)) / k
    except np.linalg.LinAlgError:          # an exactly singular covariance has no Wald statistic
        f_stat = float("nan")
    rss = float(resid @ resid)
    tss = float(np.sum((y - y.mean()) ** 2))
    r2 = 1 - rss / tss
    return {"keep": keep, "b": np.r_[b, cons], "se": se, "F": f_stat, "p": float(stats.f.sf(f_stat, k, df_t)),
            "df_t": df_t, "k": k, "g": g, "r2": r2, "r2_a": 1 - (1 - r2) * (n - 1) / df_counted,
            "rmse": float(np.sqrt(rss / df_counted)), "rss": rss, "v_slopes": v_slopes}
