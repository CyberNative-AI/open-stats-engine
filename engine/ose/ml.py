"""Shared Newton step and stopping rule for the concave maximum-likelihood estimators (logit, xtpoisson).

Both rules were found from authors' iteration logs, not from vendor documentation or code (record:
docs/estimators/logit.md, "Step rule"; docs/estimators/xtpoisson.md once built).

Step along the Newton direction d from b, with f the log likelihood:
  try s = 1; if f falls, halve s until it does not;
  otherwise try s + 1/8, then s + 1/8 + 1/4, then + 1/2, ... (the increment doubles), keeping each while f
  still rises and stopping at the first that does not. Reachable lengths: 1, 1.125, 1.375, 1.875, 2.875, ...
Stop after the first iteration where both hold:
  the log likelihood moved by less than LTOL relative to its previous value, and
  the scaled gradient g'H^-1 g at the new point is below NRTOL.

Evidence: 51WMNS (41 `xtpoisson, fe` traces; a 1/8-at-a-time expansion matched 33, this rule 41: block 3 takes
1.125 where 1.25 is higher, five 13-line traces stop at iteration 12 only with the NRTOL test) and AIZHJO
(`logit`: the two blocks that differed in the last digits under the 1/8-at-a-time rule are identical).
"""
import numpy as np

STEP_UP = 0.125    # first increment beyond a full step; doubles after each accepted increment
LTOL = 1e-7        # relative change of the log likelihood between two iterations
NRTOL = 1e-5       # g'H^-1 g at the new point, H the negative Hessian (information)
MINSTEP = 1e-10    # halving gives up below this step length


def independent_columns(values):
    """Keep the intercept and the first independent columns in varlist order."""
    accepted = np.empty((len(values), 0))
    kept = []
    for j, column in enumerate(values.T):
        centered = column - column.mean()
        norm = np.linalg.norm(centered)
        if norm:
            candidate = np.column_stack([accepted, centered / norm])
            # Averages stored as float can miss an exact identity by a rounding step.
            if np.linalg.matrix_rank(candidate, tol=np.finfo(np.float32).eps) == candidate.shape[1]:
                accepted = candidate
                kept.append(j)
    return kept


def step(f, ll, expand=True):
    """Return (s, value) for the step length along a direction; f(s) returns (log likelihood, payload).

    value is f's return at the chosen s, so the caller can reuse its payload. expand=False is the plain
    full step halved on a fall (kept for the record and tests)."""
    s = 1.0
    cur = f(s)
    if cur[0] < ll:
        while cur[0] < ll and s > MINSTEP:
            s /= 2.0
            cur = f(s)
        return s, cur
    if expand:
        inc = STEP_UP
        while True:
            more = f(s + inc)
            if more[0] <= cur[0]:
                break
            s += inc
            inc *= 2.0
            cur = more
    return s, cur


def nr_measure(g, H):
    """g'H^-1 g with H the information (negative Hessian) at the same point."""
    return float(g @ np.linalg.solve(H, g))


def converged(ll_prev, ll_new, nr):
    """The stopping rule above, evaluated after an iteration."""
    return abs(ll_new - ll_prev) < LTOL * abs(ll_prev) and nr < NRTOL
