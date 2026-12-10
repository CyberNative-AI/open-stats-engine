# Common AR(1) with heteroskedastic panel-corrected errors

`xtpcse y x i.group, hetonly corr(ar1)` fits a Prais–Winsten regression
with a shared AR(1) coefficient and one innovation variance per panel.
It uses the complete cases selected by `if` and `in`. Set the panel and time
with `xtset`. A loaded DTA file can also supply those keys through its saved
unit-delta declaration.

## Estimating rho

Fit ordinary least squares on the retained design, including factor columns
and the intercept. In a panel, estimate the slope through zero of each OLS
residual on its lag. Include a pair when its two sample observations are one
declared time step apart. Pool the cross-products within each panel across
its runs, divide by the sum of squared lag residuals, and clip that panel
slope to \([-1,1]\). Weight each clipped slope by its count of valid pairs.
A panel with zero pairs contributes zero weight to rho. It can still
contribute observations to the transformed fit.

The through-zero residual regression comes from
[Cochrane and Orcutt (1949)](https://doi.org/10.1080/01621459.1949.10483290).
The panel aggregation is an empirical result. Pair-count weighting with
clipping reproduces all seven displayed rho digits for the first fit and a
different subsample with a different design in the
[open replication package](https://doi.org/10.7910/DVN/UYWSDC).

The following absolute errors compare the alternatives on the same full OLS
residuals and the same adjacent-year pairs. The pooled column applies the
formula once to the combined sample. The weighted column applies it within
panels before clipping and averaging. For the per-panel degrees-of-freedom
variants in this table, \(k=1\). The experiment also checked the full fitted
rank and other sample, lag and aggregation choices.

| Reading | First fit, pooled | First fit, weighted | Subsample, pooled | Subsample, weighted |
| --- | ---: | ---: | ---: | ---: |
| Residual slope through zero | 0.078 | 4.8e-8 | 0.089 | 4.7e-8 |
| Reverse residual slope (`freg`) | 0.076 | 0.0090 | 0.080 | 0.016 |
| Lag cross-products over residual energy (`tscorr`) | 0.078 | 0.0071 | 0.090 | 0.0046 |
| Durbin–Watson approximation | 0.029 | 0.078 | 0.048 | 0.081 |
| Theil degrees-of-freedom variant | 0.080 | 0.0088 | 0.092 | 0.011 |
| Nagar correction to Durbin–Watson | 0.040 | 0.082 | 0.055 | 0.086 |
| Baltagi–Wu one-step moment ratio | 0.078 | 0.0046 | 0.087 | 0.0040 |

Equal weighting of the unclipped through-zero panel slopes misses by 0.056
and 0.012, respectively. The formula families are described by
[Durbin and Watson (1950)](https://doi.org/10.1093/biomet/37.3-4.409),
[Theil (1971)](https://books.google.com/books?id=X6W2AAAAIAAJ),
[Theil and Nagar (1961)](https://doi.org/10.1080/01621459.1961.10482126), and
[Baltagi and Wu (1999)](https://doi.org/10.1017/S0266466699156020).

## Fit, covariance and joint tests

For each panel and after each gap, scale the first observation of a run
by \(\sqrt{1-\rho^2}\). For the remaining observations use
\(w_t-\rho w_{t-1}\) on the outcome and all design columns, including the
intercept. Refit by least squares. The R-squared denominator is the centered
total sum of squares of the transformed outcome.
[Prais and Winsten (1954)](https://cowles.yale.edu/research/stat-383-trend-estimators-and-serial-correlation)

The covariance sandwiches the transformed design against a diagonal matrix
with the mean squared transformed residual of the observation's panel.
Coefficient tests use normal references. The overall Wald test excludes the
intercept. `testparm` uses the chosen submatrix of the coefficient covariance
and a chi-square reference after `xtpcse`. After `regress`, it uses the fit's
residual degrees of freedom for the F reference. Factor constraints include
the fitted nonbase columns of the selected term.
[Beck and Katz (1995)](https://doi.org/10.2307/2082979)

An invented, unbalanced panel with gaps, a singleton and missing or excluded
observations is checked against a dense block-covariance GLS calculation.
The open replication case credits the first `xtpcse` and its three
`testparm` blocks. A separate fit-by-fit replay checks the 32 tables that
use plain and single-factor terms.

## Factorial terms and collinearity

Factorial terms such as `i.year##i.region` expand to both main effects and
their interaction. Factor levels and base levels come from the complete-case
estimation sample. An interaction cell with no observations gets a note and
an `(empty)` row, including an empty cell that contains a base level. Empty
cells have no design column.

Sweep the raw design with the intercept first, then plain regressors, then
factor and interaction blocks in varlist order. Twice-orthogonalized residual
norms decide whether each column adds rank. The threshold is the same as for
`regress`: the largest singular value times the larger design dimension
times machine epsilon. A pivot within a factor of 100 of the threshold, or
disagreement with the SVD rank, refuses the fit.
[NumPy matrix rank](https://numpy.org/doc/1.26/reference/generated/numpy.linalg.matrix_rank.html)

When a collinear set includes an interaction cell, the fit refuses before it
prints anything. Every term in the numerical null space then has a printed
coefficient, standard error and p-value that depend on which term is omitted,
and the published convention for these fits is not settled: in both open
witnesses the published table omits other terms than its own notes name (see
below). For one factor level, our table printed a coefficient more than ten
times the published one, significant at the 1% level, where the published table
shows a coefficient that is not significant at any usual level. Both describe
the same fitted model. We refuse instead of printing either.

Plain and single-factor collinearity still fits. The table follows the
omission notes, which is what the published tables show for these designs.
Omitted columns have zero coefficients
and zero covariance rows and columns in the saved matrices, with names
prefixed by `o.`. The number of fitted coefficients is the design rank, and
the model Wald test has one fewer degree of freedom.

The saved fit tracks the support of the numerical null space. Individual
coefficient reads, coefficient tests and tables or plots that select those
terms refuse because their values depend on which term was omitted. The
fit's own table shows the omissions. `esttab, keep()` can use identified
terms, and `predict, xb` can use fitted rows and out-of-sample rows whose
linear prediction is invariant to the omission.

### Comparison with the published log

Two interaction fits in the open replication package have the same design.
The forward sweep reproduces the omission notes in both fits. The published
tables omit different terms from those named in the notes. Under the sweep,
79 rows in each table change in coefficient, standard error or omission
status, with factor coefficients moving by up to 97.5. The difference comes
from the choice of parameterization. Plain coefficients and standard errors
agree across the two parameterizations to within 3.5e-13 relative. Both fits
match the published N, rho, R-squared and Wald statistic at displayed
precision. One additional interaction row in the first fit differs in the
last displayed digit of its lower confidence limit, with identical printed
coefficient and standard error. That coefficient is identified: its weight
in the null space is about 1e-15, against 0.19 for every term in the
support. Our unrounded lower limit sits 3.4e-11 below a rounding boundary
of the seventh significant digit. Refitting with the published table's own
omission set moves it by less than 5e-13, so the omission choice does not
cause it. The published value lies on the other side of the boundary, which
needs a difference of at least about 9e-13 relative to the coefficient. That row
belongs to a fit that now refuses as a whole. Stata execution status is
`NOT RUN`.
[Open replication package](https://doi.org/10.7910/DVN/UYWSDC)

## Supported scope

Use unweighted plain and factor regressors, the `hetonly` option and
AR(1) errors through `corr(ar1)`.
Other correlation modes, covariance options, `rhotype()`, time-series
operators and undefined autocorrelation refuse. `testparm` supports plain
variables and fitted factor terms after `xtpcse` or the supported
`regress` modes.

The downstream outlier checks use `predict, leverage` after unweighted
`regress` with OLS covariance. For the QR factorization of the fitted
design, leverage at row x is the squared norm of the solution to
R-transpose times v = x. In-sample values equal the diagonal of the hat
matrix. The two calls in the open replication package reproduce the missing
counts and the subsequent outlier samples.
Algorithm source: Hoaglin and Welsch (1978), "The Hat Matrix in Regression
and ANOVA", *The American Statistician* 32(1), 17–22
([doi:10.1080/00031305.1978.10479237](https://doi.org/10.1080/00031305.1978.10479237)).
Statistic name: [Regression postestimation](https://www.stata.com/manuals15/rregresspostestimation.pdf)
