"""Distribution functions for expressions: t, chi-squared, F and the normal density.

Each takes broadcast float64 arrays (missing already screened by expr._vec) and returns an array, NaN where the
arguments fall outside the function's domain; expr._vec turns NaN into system missing. The mapping to scipy.special
is in docs/estimators/distributions.md.
"""
import numpy as np
from scipy import special as sp

_SQRT2PI = np.sqrt(2.0 * np.pi)


def _pos(df):
    return np.isfinite(df) & (df > 0)


def _prob(p):
    return (p > 0) & (p < 1)


def _guard(ok, f, *args):
    """f on the rows where ok; NaN elsewhere. Rows outside the domain get a harmless argument first."""
    args = np.broadcast_arrays(*args)
    ok = np.broadcast_to(ok, args[0].shape)
    safe = [np.where(ok, a, 1.0 if i == 0 else 0.5) for i, a in enumerate(args)]
    with np.errstate(all="ignore"):
        r = np.asarray(f(*safe), dtype=np.float64)
    return np.where(ok, r, np.nan)


def normalden(z, m=None, s=None):
    if m is None:
        return np.exp(-0.5 * z * z) / _SQRT2PI
    if s is None:
        s, m = m, 0.0
    ok = s > 0
    with np.errstate(all="ignore"):
        u = (z - m) / np.where(ok, s, 1.0)
        return np.where(ok, np.exp(-0.5 * u * u) / _SQRT2PI / np.where(ok, s, 1.0), np.nan)


def t(df, x):
    return _guard(_pos(df), lambda d, v: sp.stdtr(d, v), df, x)


def ttail(df, x):
    return _guard(_pos(df), lambda d, v: sp.stdtr(d, -v), df, x)


def invt(df, p):
    return _guard(_pos(df) & _prob(p), lambda d, q: sp.stdtrit(d, q), df, p)


def invttail(df, p):
    return _guard(_pos(df) & _prob(p), lambda d, q: 0.0 - sp.stdtrit(d, q), df, p)


def chi2(df, x):
    return _guard(_pos(df) & (x >= 0), lambda d, v: sp.chdtr(d, v), df, x)


def chi2tail(df, x):
    return _guard(_pos(df) & (x >= 0), lambda d, v: sp.chdtrc(d, v), df, x)


def invchi2(df, p):
    # chdtri(df, 1 - p) loses every digit for small p (3e-7 relative at p = 1e-10); gammaincinv takes p as given.
    return _guard(_pos(df) & _prob(p), lambda d, q: 2.0 * sp.gammaincinv(0.5 * d, q), df, p)


def invchi2tail(df, p):
    return _guard(_pos(df) & _prob(p), lambda d, q: sp.chdtri(d, q), df, p)


def F(d1, d2, x):
    return _guard(_pos(d1) & _pos(d2) & (x >= 0), lambda a, b, v: sp.fdtr(a, b, v), d1, d2, x)


def Ftail(d1, d2, x):
    return _guard(_pos(d1) & _pos(d2) & (x >= 0), lambda a, b, v: sp.fdtrc(a, b, v), d1, d2, x)


def invF(d1, d2, p):
    return _guard(_pos(d1) & _pos(d2) & _prob(p), lambda a, b, q: sp.fdtri(a, b, q), d1, d2, p)


def invFtail(d1, d2, p):
    # P(F(d1,d2) > x) = P(F(d2,d1) < 1/x), so the upper-tail inverse is the reciprocal of the lower-tail inverse
    # with the degrees of freedom swapped; fdtri(d1, d2, 1 - p) loses the digits of small p (2e-7 at p = 1e-10).
    return _guard(_pos(d1) & _pos(d2) & _prob(p), lambda a, b, q: 1.0 / sp.fdtri(b, a, q), d1, d2, p)
