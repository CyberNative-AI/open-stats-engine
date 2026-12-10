"""Distribution functions (t, chi-squared, F, normal density and the inverses) against an independent reference.

Invented arguments only; nothing here is copied from an author log. The reference below is test-only, in Python's
`decimal` at 62 working digits (50 claimed). Nothing in it is Cephes and nothing in it calls SciPy. Sources:

- log-gamma: Stirling's series with Bernoulli numbers, NIST DLMF 5.11.1, applied after shifting the argument
  above 60 with the recurrence Gamma(z+1) = z Gamma(z). Bernoulli numbers by the Akiyama-Tanigawa
  algorithm in exact fractions.
- pi: Machin's formula, 16 atan(1/5) - 4 atan(1/239).
- regularised incomplete beta I_x(a, b): the continued fraction of DLMF 8.17.22 evaluated with the modified Lentz
  method (Thompson and Barnett 1986); the symmetry I_x(a,b) = 1 - I_{1-x}(b,a) picks the side that converges.
- regularised incomplete gamma P(a, x), Q(a, x): the power series DLMF 8.7.1 and the continued fraction DLMF 8.9.2
  (Lentz), whichever converges.
- t, chi-squared, F and normal distribution functions from those through the standard identities
  (DLMF 8.17 for Student's t and F, 8.7 for chi-squared and erf).
- inverses: bracketed Newton with bisection fall-back on the reference's own forward function. The start is only a hint:
  the answer must reproduce the target to 1e-45 relative or the call raises.

Every forward value comes back as a (lower tail, upper tail) pair, each computed directly on the side where it is small,
so a 1e-200 tail keeps all its digits.
"""
from decimal import Decimal as D  # noqa: E402
from decimal import localcontext
from fractions import Fraction
from functools import lru_cache

PREC = 62          # working digits; results are good to 50
TINY = D(10) ** -300
EPS = D(10) ** -58
MAXIT = 400000


def _ctx():
    return localcontext(prec=PREC)


# --- constants -------------------------------------------------------------

def _bernoulli_even(n):
    """B_2, B_4 ... B_2n as Fractions (Akiyama-Tanigawa)."""
    out = []
    for target in range(1, n + 1):
        m = 2 * target
        a = [Fraction(0)] * (m + 1)
        for j in range(m + 1):
            a[j] = Fraction(1, j + 1)
            for k in range(j, 0, -1):
                a[k - 1] = k * (a[k - 1] - a[k])
        out.append(a[0])
    return out


@lru_cache(maxsize=None)
def _bern():
    with _ctx():
        return [D(f.numerator) / D(f.denominator) for f in _bernoulli_even(40)]


def _atan_inv(n):
    x = D(1) / D(n)
    x2 = x * x
    term = x
    s = D(0)
    k = 0
    while abs(term) > D(10) ** -(PREC + 5):
        s += term / (2 * k + 1) * (1 if k % 2 == 0 else -1)
        term *= x2
        k += 1
    return s


@lru_cache(maxsize=None)
def pi():
    with _ctx():
        return 16 * _atan_inv(5) - 4 * _atan_inv(239)


@lru_cache(maxsize=None)
def lngamma(z):
    """ln Gamma(z) for Decimal z > 0."""
    with _ctx():
        zz = z
        prod = D(1)
        while zz < 60:
            prod *= zz
            zz += 1
        s = (zz - D("0.5")) * zz.ln() - zz + (2 * pi()).ln() / 2
        z2 = zz * zz
        p = zz
        for k, b in enumerate(_bern(), start=1):
            s += b / (2 * k * (2 * k - 1) * p)
            p *= z2
        return s - prod.ln()


def lnbeta(a, b):
    with _ctx():
        return lngamma(a) + lngamma(b) - lngamma(a + b)


# --- incomplete beta -------------------------------------------------------

def _betacf(x, a, b):
    """Continued fraction for I_x(a,b) without the prefactor (DLMF 8.17.22, modified Lentz)."""
    qab, qap, qam = a + b, a + 1, a - 1
    c = D(1)
    d = 1 - qab * x / qap
    if abs(d) < TINY:
        d = TINY
    d = 1 / d
    h = d
    for m in range(1, MAXIT):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1 + aa * d
        if abs(d) < TINY:
            d = TINY
        c = 1 + aa / c
        if abs(c) < TINY:
            c = TINY
        d = 1 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1 + aa * d
        if abs(d) < TINY:
            d = TINY
        c = 1 + aa / c
        if abs(c) < TINY:
            c = TINY
        d = 1 / d
        delta = d * c
        h *= delta
        if abs(delta - 1) < EPS:
            return h
    raise RuntimeError("betacf did not converge")


def betainc_pair(x, y, a, b):
    """(I_x(a,b), 1 - I_x(a,b)), with y = 1 - x supplied exactly, both relative-accurate."""
    with _ctx():
        if x == 0:
            return D(0), D(1)
        if y == 0:
            return D(1), D(0)
        lnpre = a * x.ln() + b * y.ln() - lnbeta(a, b)
        if x < (a + 1) / (a + b + 2):
            small = (lnpre.exp() / a) * _betacf(x, a, b)
            return small, 1 - small
        small = (lnpre.exp() / b) * _betacf(y, b, a)
        return 1 - small, small


# --- incomplete gamma ------------------------------------------------------

def gammainc_pair(a, x):
    """(P(a,x), Q(a,x)) for Decimal a > 0, x >= 0."""
    with _ctx():
        if x == 0:
            return D(0), D(1)
        lnpre = -x + a * x.ln() - lngamma(a)
        if x < a + 1:
            ap = a
            delta = 1 / a
            s = delta
            for _ in range(MAXIT):
                ap += 1
                delta *= x / ap
                s += delta
                if abs(delta) < abs(s) * EPS:
                    break
            else:
                raise RuntimeError("gamma series did not converge")
            p = s * lnpre.exp()
            return p, 1 - p
        b = x + 1 - a
        c = 1 / TINY
        d = 1 / b
        h = d
        for i in range(1, MAXIT):
            an = -i * (i - a)
            b += 2
            d = an * d + b
            if abs(d) < TINY:
                d = TINY
            c = b + an / c
            if abs(c) < TINY:
                c = TINY
            d = 1 / d
            delta = d * c
            h *= delta
            if abs(delta - 1) < EPS:
                break
        else:
            raise RuntimeError("gamma continued fraction did not converge")
        q = lnpre.exp() * h
        return 1 - q, q


# --- distributions: each returns (lower, upper) ------------------------------

def t_pair(df, t):
    """(P(T <= t), P(T > t)) for Student's t with df degrees of freedom."""
    with _ctx():
        df, t = D(df), D(t)
        if t == 0:
            return D("0.5"), D("0.5")
        t2 = t * t
        x = df / (df + t2)
        y = t2 / (df + t2)
        lo, up = betainc_pair(x, y, df / 2, D("0.5"))   # I_x(df/2, 1/2) = P(|T| > |t|)
        two_tail = lo
        half = two_tail / 2
        if t > 0:
            return 1 - half, half
        return half, 1 - half


def chi2_pair(df, x):
    with _ctx():
        return gammainc_pair(D(df) / 2, D(x) / 2)


def f_pair(d1, d2, f):
    with _ctx():
        d1, d2, f = D(d1), D(d2), D(f)
        den = d1 * f + d2
        return betainc_pair(d1 * f / den, d2 / den, d1 / 2, d2 / 2)


def normal_pair(z):
    with _ctx():
        z = D(z)
        if z == 0:
            return D("0.5"), D("0.5")
        p, q = gammainc_pair(D("0.5"), z * z / 2)   # P(1/2, z^2/2) = erf(|z|/sqrt 2)
        if z > 0:
            return 1 - q / 2, q / 2
        return q / 2, 1 - q / 2


def normalden(z):
    with _ctx():
        z = D(z)
        return (-(z * z) / 2).exp() / (2 * pi()).sqrt()


# --- densities (for Newton) -------------------------------------------------

def t_pdf(df, t):
    with _ctx():
        df, t = D(df), D(t)
        lg = lngamma((df + 1) / 2) - lngamma(df / 2) - (df * pi()).ln() / 2
        return (lg - (df + 1) / 2 * (1 + t * t / df).ln()).exp()


def chi2_pdf(df, x):
    with _ctx():
        k, x = D(df) / 2, D(x)
        return (-x / 2 + (k - 1) * x.ln() - k * D(2).ln() - lngamma(k)).exp()


def f_pdf(d1, d2, f):
    with _ctx():
        d1, d2, f = D(d1), D(d2), D(f)
        e = (d1 * (d1 * f).ln() + d2 * d2.ln() - (d1 + d2) * (d1 * f + d2).ln()) / 2 - f.ln() - lnbeta(d1 / 2, d2 / 2)
        return e.exp()


# --- inverses ---------------------------------------------------------------

def _solve(fwd, pdf, target, start, upper):
    """Positive root x of fwd(x)[side] = target, side = upper tail or lower tail. `start` is only a hint."""
    with _ctx():
        side = 1 if upper else 0
        sign = -1 if upper else 1       # d(side)/dx = sign * pdf(x)

        def g(x):
            return fwd(x)[side] - target

        def root_above(gv):              # is the root above x?
            return gv < 0 if sign > 0 else gv > 0

        x = D(start)
        if x <= 0:
            x = D(1)
        lo = hi = None
        gx = g(x)
        if gx == 0:
            return x
        if root_above(gx):
            lo = x
        else:
            hi = x
        step = D("1.01")
        for _ in range(60):
            if lo is not None and hi is not None:
                break
            x = x * step if lo is not None else x / step
            step = step * step
            if root_above(g(x)):
                lo = x
            else:
                hi = x
        if lo is None or hi is None:
            raise RuntimeError("could not bracket")
        x = (lo + hi) / 2
        for _ in range(500):
            gx = g(x)
            if root_above(gx):
                lo = x
            else:
                hi = x
            d = sign * pdf(x)
            xn = x - gx / d if d != 0 else (lo + hi) / 2
            if not (lo < xn < hi):
                xn = (lo + hi) / 2
            if abs(xn - x) <= abs(xn) * D(10) ** -52:
                x = xn
                break
            x = xn
        else:
            raise RuntimeError("inverse did not converge")
        resid = abs(fwd(x)[side] - target)
        if resid > target * D(10) ** -45:
            raise RuntimeError("inverse residual %s" % resid)
        return x


def invt_tail(df, p, start):
    """x with P(T > x) = p, p in (0,1)."""
    with _ctx():
        df, p = D(df), D(p)
        if p == D("0.5"):
            return D(0)
        if p > D("0.5"):
            return -invt_tail(df, 1 - p, -D(start))
        return _solve(lambda x: t_pair(df, x), lambda x: t_pdf(df, x), p, abs(D(start)), True)


def invchi2_tail(df, p, start):
    with _ctx():
        df, p = D(df), D(p)
        return _solve(lambda x: chi2_pair(df, x), lambda x: chi2_pdf(df, x), p, D(start), True)


def invchi2_lower(df, p, start):
    with _ctx():
        df, p = D(df), D(p)
        return _solve(lambda x: chi2_pair(df, x), lambda x: chi2_pdf(df, x), p, D(start), False)


def invf_tail(d1, d2, p, start):
    with _ctx():
        d1, d2, p = D(d1), D(d2), D(p)
        return _solve(lambda x: f_pair(d1, d2, x), lambda x: f_pdf(d1, d2, x), p, D(start), True)


def invf_lower(d1, d2, p, start):
    with _ctx():
        d1, d2, p = D(d1), D(d2), D(p)
        return _solve(lambda x: f_pair(d1, d2, x), lambda x: f_pdf(d1, d2, x), p, D(start), False)


def invnormal(p, start):
    with _ctx():
        p = D(p)
        if p == D("0.5"):
            return D(0)
        y = _solve(normal_pair, normalden, p if p < D("0.5") else 1 - p, abs(D(start)), True)
        return -y if p < D("0.5") else y


# =============================================================================================================
# The tests
# =============================================================================================================
import io  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "engine"))

from ose import commands  # noqa: E402,F401
from ose import distfns as E  # noqa: E402
from ose import missing as M  # noqa: E402
from ose.dataset import Dataset, Variable  # noqa: E402
from ose.errors import Unsupported  # noqa: E402
from ose.interp import Interp  # noqa: E402

BAR = D("1e-12")

# Grids. QUICK runs by default (about half a minute: the reference is exact, so it is slow); FULL is the grid the
# record in docs/estimators/distributions.md comes from: OSE_DIST_FULL=1 python tests/unit/test_distributions.py
QUICK = dict(
    df=[1, 2, 5, 30, 456, 1e4, 2.5],
    t=[-40, -10, -1, 0, 0.3, 5, 40],
    p=[1e-10, 1e-4, 0.025, 0.5, 0.975, 1 - 1e-10],
    k=[1e-3, 0.5, 1, 5],
    fpairs=[(1, 1), (2, 5), (5, 30), (30, 456), (456, 1e4), (2.5, 7.3)],
    f=[0.001, 0.5, 2, 100],
    z=[-37, -5, -0.1, 0, 3],
)
FULL = dict(
    df=[1, 2, 5, 30, 456, 1e4, 0.5, 2.5, 33.3, 456.5],
    t=[-40, -10, -3, -1, -0.1, 0, 0.3, 2, 5, 40],
    p=[1e-10, 1e-8, 1e-6, 1e-4, 0.01, 0.025, 0.1, 0.3, 0.5, 0.7, 0.9, 0.975, 0.99,
       1 - 1e-4, 1 - 1e-6, 1 - 1e-8, 1 - 1e-10],
    k=[1e-3, 0.1, 0.5, 1, 2, 5, 20],
    fpairs=[(1, 1), (2, 5), (5, 30), (30, 456), (456, 1e4), (1e4, 2), (1, 1e4), (2.5, 7.3), (0.5, 33.3)],
    f=[0.001, 0.1, 0.5, 1, 2, 5, 20, 100],
    z=[-37, -10, -5, -1, -0.1, 0, 0.5, 3, 8],
)
FUNCTIONS = ["t", "ttail", "invt", "invttail", "normalden", "chi2", "chi2tail", "invchi2", "invchi2tail",
             "F", "Ftail", "invF", "invFtail", "normal", "invnormal"]


class Table:
    def __init__(self):
        self.rows = {}

    def add(self, name, got, ref, args):
        ref = D(ref)
        w = self.rows.setdefault(name, [D(0), None, 0, 0])
        if ref != 0 and abs(ref) < D("1e-290"):       # below double precision's normal range: not comparable
            w[3] += 1
            return
        g = D(float(got)) if np.isfinite(got) else D("Infinity")
        r = abs(g - ref) / abs(ref) if ref != 0 else abs(g)
        w[2] += 1
        if r > w[0]:
            w[0], w[1] = r, args


def sc(f, *a):
    return float(f(*[np.array(x, dtype=np.float64) for x in a]))


def measure(g):
    tb = Table()
    for df in g["df"]:
        for x in g["t"]:
            lo, up = t_pair(df, D(x))
            tb.add("t", sc(E.t, df, x), lo, (df, x))
            tb.add("ttail", sc(E.ttail, df, x), up, (df, x))
        for p in g["p"]:
            ref = invt_tail(df, p, sc(E.invttail, df, p))
            tb.add("invttail", sc(E.invttail, df, p), ref, (df, p))
            tb.add("invt", sc(E.invt, df, p), -invt_tail(df, p, sc(E.invttail, df, p)), (df, p))
        for k in g["k"]:
            x = df * k
            lo, up = chi2_pair(df, D(x))
            tb.add("chi2", sc(E.chi2, df, x), lo, (df, x))
            tb.add("chi2tail", sc(E.chi2tail, df, x), up, (df, x))
        for p in g["p"]:
            a, b = sc(E.invchi2tail, df, p), sc(E.invchi2, df, p)
            tb.add("invchi2tail", a, invchi2_tail(df, p, a), (df, p))
            tb.add("invchi2", b, invchi2_lower(df, p, b), (df, p))
    for d1, d2 in g["fpairs"]:
        for f in g["f"]:
            lo, up = f_pair(d1, d2, D(f))
            tb.add("F", sc(E.F, d1, d2, f), lo, (d1, d2, f))
            tb.add("Ftail", sc(E.Ftail, d1, d2, f), up, (d1, d2, f))
        for p in g["p"]:
            a, b = sc(E.invFtail, d1, d2, p), sc(E.invF, d1, d2, p)
            tb.add("invFtail", a, invf_tail(d1, d2, p, a), (d1, d2, p))
            tb.add("invF", b, invf_lower(d1, d2, p, b), (d1, d2, p))
    for z in g["z"] + [-40, 1e-3, 12]:
        tb.add("normalden", sc(E.normalden, z), normalden(D(z)), (z,))
        tb.add("normalden", sc(E.normalden, z, 2.5), normalden(D(z) / D("2.5")) / D("2.5"), (z, 2.5))
        tb.add("normalden", sc(E.normalden, z, -1.5, 0.3), normalden((D(z) + D("1.5")) / D("0.3")) / D("0.3"), (z, -1.5, 0.3))
    from scipy.special import ndtr
    for z in g["z"]:
        tb.add("normal", float(ndtr(z)), normal_pair(D(z))[0], (z,))
    it = Interp(out=io.StringIO())
    it.ds = Dataset([Variable("p", "double", np.array(g["p"] + [1e-20, 1e-300, 1e-310, 5e-324, 1 - 2 ** -53]))])
    it.dispatch("gen double z = invnormal(p)")
    zz = it.ds.find("z").data
    for p, got in zip(g["p"] + [1e-20, 1e-300, 1e-310, 5e-324, 1 - 2 ** -53], zz):
        tb.add("invnormal", got, invnormal(p, 1.0), (p,))
    return tb


@pytest.fixture(scope="module")
def table():
    return measure(FULL if os.environ.get("OSE_DIST_FULL") else QUICK)


def render(tb):
    lines = ["| function | grid points | skipped (reference below 1e-290) | largest relative difference | at |",
             "|---|---|---|---|---|"]
    for name in FUNCTIONS:
        w = tb.rows[name]
        lines.append("| `%s` | %d | %d | %.2e | %s |" % (name, w[2], w[3], w[0], ", ".join(repr(a) for a in w[1])))
    return "\n".join(lines)


@pytest.mark.parametrize("name", FUNCTIONS)
def test_function_matches_the_decimal_reference(table, name):
    w = table.rows[name]
    assert w[2] > 0
    assert w[0] <= BAR, "%s: relative difference %.3e at %r" % (name, w[0], w[1])


def test_reference_itself_closed_forms():
    # Cases with an elementary closed form, to 1e-50 (the expected values are computed at the reference's precision).
    with _ctx():
        _closed_forms()


def _closed_forms():
    tol = D("1e-50")
    t = D("1.7")
    assert abs(t_pair(2, t)[0] - (D("0.5") + t / (2 * (2 + t * t).sqrt()))) < tol
    x = D("3.3")
    assert abs(chi2_pair(2, x)[1] - (-x / 2).exp()) < tol
    assert abs(f_pair(2, 2, D("2.5"))[0] - D("2.5") / D("3.5")) < tol
    assert abs(lngamma(D("0.5")) - pi().ln() / 2) < tol
    assert abs(lngamma(D(5)) - D(24).ln()) < tol
    assert abs(chi2_pair(1, D("2.7"))[0] - (2 * normal_pair(D("2.7").sqrt())[0] - 1)) < tol
    assert abs(pi() - D("3.14159265358979323846264338327950288419716939937510582097494")) < D("1e-58")


def test_reference_working_precision_is_enough():
    # The reference works at 62 digits and claims 50: recompute three tails at 80 digits and compare.
    global PREC

    def three():
        return [t_pair(456, D("-10"))[0], chi2_pair(456.5, D("45.65"))[1], f_pair(456, 10000, D("0.1"))[0]]

    base = three()
    old = PREC
    try:
        PREC = 80
        lngamma.cache_clear()
        pi.cache_clear()
        _bern.cache_clear()
        fine = three()
    finally:
        PREC = old
        lngamma.cache_clear()
        pi.cache_clear()
        _bern.cache_clear()
    for a, b in zip(base, fine):
        assert abs(a - b) / b < D("1e-50")


def test_do_file_arguments():
    # The twelve invttail() calls of the EX9SDT appendix: df 456, 477, 476 at p = 0.025. The stop rule is 1e-12.
    for df in (456, 477, 476):
        got = sc(E.invttail, df, 0.025)
        ref = invt_tail(df, 0.025, got)
        assert abs(D(got) - ref) / ref <= BAR


def mk(**cols):
    out = io.StringIO()
    it = Interp(out=out)
    it.ds = Dataset([Variable(n, "double", np.asarray(v, dtype=np.float64)) for n, v in cols.items()])
    return it, out


def val(it, name):
    return it.ds.find(name).data


def test_through_the_expression_evaluator():
    it, out = mk(x=[0.0, 1.0, 2.0, M.SYSMISS])
    it.dispatch("gen double a = ttail(10, x)")
    it.dispatch("gen double b = t(10, x)")
    a, b = val(it, "a"), val(it, "b")
    assert a[3] >= M.SYSMISS and b[3] >= M.SYSMISS            # a missing argument gives missing
    assert np.allclose(a[:3] + b[:3], 1.0, rtol=0, atol=1e-15)
    assert abs(a[1] - float(t_pair(10, D(1))[1])) / a[1] < 1e-12
    it.dispatch("gen double c = invttail(456, 0.025)")
    assert abs(val(it, "c")[0] - 1.9651799346026575) < 1e-14   # reference value, printed to 17 digits


@pytest.mark.parametrize("expr", [
    "t(0,1)", "t(-3,1)", "ttail(0,1)", "invt(5,0)", "invt(5,1)", "invttail(5,-0.1)", "invttail(5,1.1)", "invttail(0,0.5)",
    "chi2(0,1)", "chi2(3,-1)", "chi2tail(3,-1)", "invchi2(3,0)", "invchi2(3,1)", "invchi2tail(-1,0.5)",
    "F(0,3,1)", "F(3,0,1)", "F(3,4,-1)", "Ftail(3,4,-1)", "invF(3,4,0)", "invF(3,4,1)", "invFtail(0,4,0.5)",
    "normalden(1,0)", "normalden(1,-2)", "normalden(1,0,-1)", "invnormal(0)", "invnormal(1)",
])
def test_out_of_domain_is_missing(expr):
    # Not witnessed in any author log: the brief settles these as missing, as invnormal() already was.
    it, _ = mk(x=[1.0])
    it.dispatch("gen double y = %s" % expr)
    assert val(it, "y")[0] >= M.SYSMISS


def test_vectorised_with_a_column_of_degrees_of_freedom_and_a_missing_one():
    it, _ = mk(df=[1.0, 5.0, 2.5, M.SYSMISS], p=[0.975, 0.975, 0.975, 0.975])
    it.dispatch("gen double q = invt(df, p)")
    q = val(it, "q")
    assert q[3] >= M.SYSMISS
    for i, df in enumerate((1, 5, 2.5)):
        got = q[i]
        ref = -invt_tail(df, 0.975, got)
        assert abs(D(got) - ref) / abs(ref) <= BAR


@pytest.mark.parametrize("expr", ["nt(5,1,2)", "nchi2(5,1,2)", "nF(3,4,1,2)", "binomial(10,3,0.5)", "poisson(2,3)",
                                  "gammap(2,3)", "ibeta(2,3,0.5)", "invnttail(5,1,0.1)"])
def test_noncentral_and_discrete_stay_unknown(expr):
    it, _ = mk(x=[1.0])
    with pytest.raises(Unsupported):
        it.dispatch("gen double y = %s" % expr)


@pytest.mark.parametrize("expr", ["ttail(5)", "ttail(5,1,2)", "chi2()", "F(3,4)", "normalden()", "normalden(1,2,3,4)"])
def test_wrong_argument_count_is_unsupported(expr):
    it, _ = mk(x=[1.0])
    with pytest.raises(Unsupported):
        it.dispatch("gen double y = %s" % expr)


def test_invnormal_has_no_clip():
    # The old clip returned invnormal(1e-300) for every smaller p, 3.7% off at 5e-324; above 1 - 2^-53 it is no change.
    for p in (1e-300, 1e-305, 1e-310, 5e-324):
        it, _ = mk(p=[p])
        it.dispatch("gen double z = invnormal(p)")
        got = val(it, "z")[0]
        assert abs(D(got) - invnormal(p, got)) / abs(invnormal(p, got)) <= BAR


if __name__ == "__main__":
    tb = measure(FULL if os.environ.get("OSE_DIST_FULL") else QUICK)
    print(render(tb))
