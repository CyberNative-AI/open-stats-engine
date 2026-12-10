# `ivregress 2sls` with robust covariance

The command fits unweighted 2SLS with an intercept and `robust` or
`vce(robust)`. It accepts `if` and `in`, included `i.` factors, and `eststo:`.
Included controls may appear on either side of the single
`(endogenous = excluded instruments)` group. The command stores fitted
coefficients, HC0 covariance, the sample and model statistics. An `esttab`
RTF export uses the same stored coefficients and normal inference.

Let `D` denote the endogenous columns, `W` the included controls and
intercept, and `Q` the excluded instruments. The structural matrix is
`X = [D, W]` and the instrument matrix is `Z = [W, Q]`. On their common
complete-case sample, a reduced QR decomposition of `Z` supplies an
orthonormal basis `U`. Project `X` to `H = U(U'X)` and solve least squares of
`y` on `H`. Use the structural residual `u = y − Xb`. With `H = QR`, the
influence matrix is `R⁻¹Q' diag(u)` and the covariance is that matrix times
its transpose. This is the HC0 sandwich without a degrees-of-freedom
multiplier. Use normal z inference with 95% intervals, `sqrt(u'u/N)` for Root
MSE, centered TSS for R², and a robust joint Wald χ² test of the slopes.

The factor rule and legacy table layout come from the [open UYWSDC deposit],
log file 7161797 lines 2032–2230. See [decision 11.1] for empty factors and
the highest-populated omission. Weights, other methods or covariance
options, `small`, `noconstant`, time-series terms, interactions, explicit
factor notation other than plain `i.var`, and factors among the endogenous
or excluded instrument terms are outside this command's scope. Remaining
rank deficiencies and underidentification refuse before table output.

An independent check (written apart from the engine) verified the formula with an instrument-moment
sandwich and exact rational arithmetic on a synthetic fixture, and matched
336 of 336 numeric cells in the author's first robust 2SLS fit. The unit
test runs the engine command against the same fixture and compares all
eight coefficients and all 64 covariance entries at `1e-10` relative
tolerance. The fixture and reference JSON are in
`tests/unit/fixtures/ivregress/`. The open case manifest records the input
hashes. See the [general 2SLS formula].

## First stages and postestimation

Let `p` be the number of endogenous variables, `q` the number of excluded
instruments, `P_A` the orthogonal projection onto the columns of matrix
`A`, and `M_A = I − P_A`. All diagnostics reuse the structural fit's
complete-case sample and factor columns. The postestimation commands read
the active robust 2SLS fit for that sample.

- `ivregress 2sls` with the `first` and `robust` options prints the OLS
  regression of each endogenous variable on `Z` before the structural table. Use residual
  degrees of freedom `N − rank(Z)` for t inference, adjusted R² and Root
  MSE. Scale HC0 by `N/(N − k_nom)` for the reported standard errors and
  model F. The nominal count includes the intercept, continuous controls
  and excluded instruments, and every nonmissing level of each included
  factor in the dataset in memory, including empty and base levels.
- `estat firststage, all` uses HC0 scaled by `N/(N − rank(Z))` for the joint
  excluded-instrument F with `(q, N − rank(Z))` degrees of freedom.
  Ordinary partial R² measures the share of `M_W D` explained by
  `M_W Q`, one endogenous column at a time. Shea's R² also partials
  each actual and fitted endogenous column against the other columns
  in its own matrix and takes their squared partial correlation. The
  adjustment with an intercept is `1 − (1 − Shea R²)(N − 1)/(N − k_nom + 1)`.
  See [Shea (1997)] and the [working paper].
- `estat endogenous` forms first-stage residuals `V = M_Z D`.
  For the score test, the rows of `G` are the products of `M_X V`
  with the OLS residual `M_X y`. With `s` the vector of column sums
  of `G`, use `s'(G'G)⁻¹s` with `p` chi-square degrees of freedom.
  The regression test fits OLS on `[X, V]` and tests the `V`
  coefficients jointly. Scale their HC0 covariance block by
  `N/(N − rank([X, V]))` and use F degrees of freedom
  `(p, N − rank([X, V]))`. See [Wooldridge (1995)] and [Wooldridge
  (2010), §§6.2–6.3][Wooldridge (2010)].
- `estat overid` uses the same uncentered score calculation with rows
  of `G` formed from the structural residual `u` times the rows of
  `M_H Q₂`. A pivoted QR decomposition selects `q − p` independent
  residualized instrument columns `Q₂`. The chi-square test has
  `q − p` degrees of freedom. A just-identified model has no
  overidentifying restrictions and refuses. See [Wooldridge (1995)]
  and [Wooldridge (2010), §6.3][Wooldridge (2010)].

The first-stage and diagnostic covariances have separate corrections.
Singular score Grams, singular tested covariance blocks, deficient
augmented designs and unavailable residual degrees of freedom refuse.
A separate SVD-based comparison reproduced 3,212 cells across the four
distinct specifications in the [open UYWSDC deposit]. This includes the
just-identified example with 436 observations and ranks 71 for `Z` and
73 for `[X, V]`. Its robust regression statistic and p-value equal the
authors' printed values (Dataverse file 7161797, log line 9308). Using the
instrument rank in the multiplier gives `1.34808` instead. The offline
tests read the commands and expected tables from the cached, hash-verified
open deposit.

[open UYWSDC deposit]: https://doi.org/10.7910/DVN/UYWSDC
[decision 11.1]: ../decisions.md#111-ivregress-reads-factor-levels-from-the-dataset-2026-11-27
[general 2SLS formula]: https://www.stata.com/manuals/rivregress.pdf
[Wooldridge (1995)]: https://www.wiley.com/en-se/advances-in-econometrics-and-quantitative-economics-essays-in-honor-of-professor-c.r.-rao-p-9781557863829 "Score Diagnostics for Linear Models Estimated by Two Stage Least Squares, pp. 66–87"
[Wooldridge (2010)]: https://mitpress.mit.edu/9780262232586/econometric-analysis-of-cross-section-and-panel-data/ "Econometric Analysis of Cross Section and Panel Data, 2nd ed."
[Shea (1997)]: https://doi.org/10.1162/rest.1997.79.2.348 "Instrument Relevance in Multivariate Linear Models: A Simple Measure"
[working paper]: https://www.nber.org/papers/t0193
