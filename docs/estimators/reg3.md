# Default three-stage least squares

`reg3 (y1 x1 y2) (y2 x2 y1) …` fits a simultaneous system with distinct
outcomes and plain numeric variable names. Every equation includes an
intercept. The sample contains only rows complete across the entire
system. The equation outcomes are endogenous. The instruments are the
union of the other right-hand-side variables, plus a constant.

The command supports the unweighted, noniterated fit with 95% normal
intervals. Options, sample qualifiers, factor and time-series terms,
post-estimation readers, and unwitnessed layouts raise `Unsupported`.
The renderer uses the layout witnessed in the open [PNRXXK replication
package](https://doi.org/10.7910/DVN/PNRXXK). It accepts an 80- or
81-column session with no explicit version or with `version 10`.
Rank-deficient first stages and unidentified systems also raise
`Unsupported` before any table is emitted.

## Estimate and covariance

Let \(X=\operatorname{diag}(X_1,\ldots,X_m)\) stack the structural designs
and let \(y\) stack the outcomes. If \(Q\) is an orthonormal basis for the
instrument matrix, then \(P_Z=QQ^\top\).

1. Solve each equation by two-stage least squares using \(Q^\top X_i\)
   and \(Q^\top y_i\). Compute each residual against the observed
   regressors. With the residual vectors as columns of \(E\), use
   \(\Sigma=E^\top E/N\).
2. Whiten the projected equation blocks by solving with the
   Cholesky factor of \(\Sigma\). Solve the whitened system by QR.
   This gives \(\widehat b=(X^\top W X)^{-1}X^\top W y\), where
   \(W=\Sigma^{-1}\otimes P_Z\).
3. Recover \(V=(X^\top W X)^{-1}\) from the triangular QR factor. The
   projected designs use unit-norm columns during the solve. The
   reported coefficients and covariance use the original units.
   Each standard error is \(\sqrt{V_{jj}}\), the z statistic is
   \(b_j/\sqrt{V_{jj}}\), and the two-sided probability and interval use
   the standard normal distribution.

[Zellner and Theil (1962), *Econometrica* 30(1), 54–78](https://doi.org/10.2307/1911293) ·
[Greene, *Econometric Analysis*, 8th ed., ch. 10, three-stage least squares](https://www.pearson.de/media/muster/ext/9781292231150.pdf)

## Equation summary

`Obs` is the system sample size. From each equation's final 3SLS
structural residuals, compute \(\mathrm{RMSE}=\sqrt{\mathrm{RSS}/N}\)
and \(R^2=1-\mathrm{RSS}/\mathrm{TSS}\), with the outcome centered on its
sample mean for TSS.

The model test uses the slope coefficients and their within-equation
covariance block. On the retained set \(J\) it reports
\(b_J^\top V_{JJ}^{-1}b_J\). `Parms` counts the retained restrictions,
and `P` is the upper tail of the chi-square distribution with that
many degrees of freedom. The intercept is outside this test.

All six PNRXXK summary rows match when the GDP slope is omitted from
the Wald restrictions. It remains in the estimates. The smallest
largest-diagonal sweep pivot in each slope covariance is the GDP pivot,
at \(1.34\) to \(1.67\times10^{-24}\) relative to the largest original
diagonal. The next pivot is the population slope, at \(1.08\) to
\(1.27\times10^{-18}\). The log establishes this separation, with limited
evidence about the inverse's exact cutoff. The engine checks the retained
rank at both \(2\times10^{-24}\) and \(10^{-18}\) in the original units.
It refuses the table if the two ranks disagree, if the rank is zero, or
if more than one restriction would be dropped. The Wald solve scales the
retained block by its standard errors to preserve numerical precision.

[Goodnight (1979), *The American Statistician* 33(3), 149–158](https://doi.org/10.1080/00031305.1979.10482685) ·
[PNRXXK author log](https://doi.org/10.7910/DVN/PNRXXK)

## Reproduction

Both unmodified PNRXXK systems run through the normal do-file
interpreter. The complete samples have 710 and 847 rows. The existing
`generate` command stores the interaction variables as single-precision
floats. All six summary rows and the two coefficient tables, including
the instrument lists, agree with the author log at printed precision.

An independent standard-library Python implementation uses explicit
normal equations and its own DTA reader. `test_reg3.py` runs it with
`python -I` when `OSE_3SLS_ORACLE` points to the standalone `t3sls.py`
script. The test compares the unrounded coefficients and standard
errors from all 92 rows against that implementation.

| System | Pairs | Max absolute β difference | Max relative β difference | Max absolute SE difference | Max relative SE difference |
| --- | ---: | ---: | ---: | ---: | ---: |
| Inflation | 46 | \(6.42\times10^{-9}\) | \(3.97\times10^{-10}\) | \(1.16\times10^{-11}\) | \(4.00\times10^{-13}\) |
| Structural adjustment | 46 | \(5.24\times10^{-9}\) | \(8.90\times10^{-10}\) | \(1.32\times10^{-11}\) | \(5.44\times10^{-13}\) |
