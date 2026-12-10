# Distribution functions: `t`, `chi2`, `F` and the normal density

**Status (2026-11-25):** built in `engine/ose/distfns.py`, registered in the `FUNCS` table of `engine/ose/expr.py`.
Test: `tests/unit/test_distributions.py` (invented arguments, the 50-digit reference) and
`tests/unit/logderived/test_distribution_logs.py` (the one author log that uses them).

## Functions and mapping

Every function takes numeric columns or constants, broadcasts them, and returns missing where any argument is
missing. SciPy is the numerical library (`scipy.special`); the engine already depends on it and the browser build
loads it.

| Function | Result | `scipy.special` call |
|---|---|---|
| `t(df,x)` | P(T ≤ x) | `stdtr(df, x)` |
| `ttail(df,x)` | P(T > x) | `stdtr(df, -x)` (the symmetric tail, so a small tail keeps its digits) |
| `invt(df,p)` | x with `t(df,x) = p` | `stdtrit(df, p)` |
| `invttail(df,p)` | x with `ttail(df,x) = p` | `0 - stdtrit(df, p)` |
| `chi2(df,x)` | P(X ≤ x) | `chdtr(df, x)` |
| `chi2tail(df,x)` | P(X > x) | `chdtrc(df, x)` |
| `invchi2(df,p)` | x with `chi2(df,x) = p` | `2 * gammaincinv(df/2, p)` |
| `invchi2tail(df,p)` | x with `chi2tail(df,x) = p` | `chdtri(df, p)` |
| `F(d1,d2,f)` | P(F ≤ f) | `fdtr(d1, d2, f)` |
| `Ftail(d1,d2,f)` | P(F > f) | `fdtrc(d1, d2, f)` |
| `invF(d1,d2,p)` | f with `F(d1,d2,f) = p` | `fdtri(d1, d2, p)` |
| `invFtail(d1,d2,p)` | f with `Ftail(d1,d2,f) = p` | `1 / fdtri(d2, d1, p)` |
| `normalden(z)`, `normalden(x,s)`, `normalden(x,m,s)` | density | `exp(-u²/2)/√(2π)` with `u = (x-m)/s`, divided by `s` |

Two inverses are not the obvious call. `chdtri(df, 1 - p)` for `invchi2` and `fdtri(d1, d2, 1 - p)` for
`invFtail` throw away the digits of a small `p` (relative error 3e-7 and 2e-7 at `p` = 1e-10, measured against the
reference below). `invchi2` goes through `gammaincinv`, which takes `p` as given. For `invFtail`,
P(F(d1,d2) > x) = P(F(d2,d1) < 1/x), so the upper-tail inverse is the reciprocal of the lower-tail inverse with the
degrees of freedom swapped.

## Domain

Degrees of freedom may be any finite number above 0 (non-integer allowed). Out of domain returns missing:
`df ≤ 0`; `p` outside (0, 1) for every inverse; `x < 0` for `chi2`, `chi2tail`, `F`, `Ftail`; `s ≤ 0` for
`normalden`. **No author log yet for any of these rules**; the brief settled them as missing, as `invnormal()`
already was. A wrong argument count (for example `ttail(5)`) raises `Unsupported`. The non-central forms
(`nt`, `nchi2`, `nF` and their inverses), `binomial*`, `poisson*`, `gamma*` and `ibeta` are still unknown functions
and refuse.

## Independent check

`tests/unit/test_distributions.py` carries a reference written in Python's `decimal` at 62 working digits (50
claimed; the test recomputes three tails at 80 digits to confirm). It is not Cephes and does not call SciPy.
Sources:

- log-gamma: Stirling's series with Bernoulli numbers (NIST DLMF 5.11), after shifting the argument above 60;
- the regularised incomplete beta: the continued fraction of DLMF 8.17(v), evaluated with the modified Lentz method
  (Thompson and Barnett, 1986), on whichever side of the symmetry converges;
- the regularised incomplete gamma: the power series and the continued fraction of DLMF 8.7 and 8.9;
- t, F, chi-squared and the normal from those by the standard identities;
- inverses by bracketed Newton with bisection on the reference's own forward function; the engine's value is only a
  starting hint, and the root must reproduce the target to 1e-45 or the reference raises.

The reference reproduces closed forms (t with 2 df, chi-squared with 2 df, F(2,2), the log-gamma of 1/2 and 5) to
1e-50. The default test grid takes about half a minute; the grid below is the full one
(`OSE_DIST_FULL=1 python tests/unit/test_distributions.py` prints this table).

Grid: df 1, 2, 5, 30, 456, 10,000, plus the non-integers 0.5, 2.5, 33.3 and 456.5; `t` from −40 to 40; `p` from 1e-10
to 1 − 1e-10 (17 values); chi-squared arguments at 0.001 to 20 times df; nine F pairs from (1, 1) to (1, 10,000).
The test fails above 1e-12 relative. Largest relative difference found, 2026-11-25, SciPy 1.18.1:

| function | grid points | skipped (reference below 1e-290) | largest relative difference | at |
|---|---|---|---|---|
| `t` | 99 | 1 | 6.94e-15 | 456, -10 |
| `ttail` | 99 | 1 | 2.02e-15 | 10000, 5 |
| `invt` | 170 | 0 | 8.07e-16 | 2.5, 0.3 |
| `invttail` | 170 | 0 | 8.07e-16 | 2.5, 0.3 |
| `normalden` | 31 | 5 | 8.20e-14 | -10, -1.5, 0.3 |
| `chi2` | 65 | 5 | 2.49e-13 | 456.5, 45.65 |
| `chi2tail` | 65 | 5 | 6.08e-14 | 456.5, 2282.5 |
| `invchi2` | 170 | 0 | 9.31e-15 | 0.5, 1e-08 |
| `invchi2tail` | 170 | 0 | 1.23e-14 | 1, 0.3 |
| `F` | 70 | 2 | 4.76e-14 | 456, 10000, 0.1 |
| `Ftail` | 70 | 2 | 5.22e-14 | 456, 10000, 2 |
| `invF` | 153 | 0 | 1.96e-15 | 5, 30, 0.9999999999 |
| `invFtail` | 153 | 0 | 1.86e-15 | 5, 30, 1e-10 |
| `normal` | 8 | 1 | 7.41e-15 | -10 |
| `invnormal` | 22 | 0 | 1.76e-16 | 0.9 |

What the grid does not show: below 1e-290 a result is subnormal in double precision and not compared (skipped
column; the engine returns whatever SciPy returns there). The `normalden` maximum is the conditioning of the
float subtraction `(x - m)/s` inside an exponential, not the library. `chi2` at 456.5 df is the weakest forward
function (2.5e-13, four times under the bar). All of this was measured with the SciPy on the build host; the
browser build loads its own SciPy and the check was not run there.

## `invnormal()` clip

The old `invnormal()` clipped `p` to [1e-300, 1 − 1e-16] before calling `ndtri`. The upper end is the largest
double below 1, so it changed nothing; the lower end returned `invnormal(1e-300)` for every smaller `p`: 3.7% off at
`p` = 5e-324. The clip is gone; `p` outside (0, 1) is still missing. Against the reference the largest relative
difference over the grid, including 1e-310 and 5e-324, is 1.8e-16.

## Author-log evidence

The only author log replayed: EX9SDT's Figure A.2 block, twelve `replace ... invttail(n-1, 0.025) ...` lines at df 456,
476 and 477. They print only a count of changed observations, so the counts match, and the bounds stored in the
variables are also compared with the reference (mean ± `invttail` × sd/√n, float storage, 1e-6). The other functions
have no author log in the open list yet.
