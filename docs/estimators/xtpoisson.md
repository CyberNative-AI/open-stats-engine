# Conditional fixed-effects Poisson

`xtpoisson y x i.t, fe vce(robust)` fits a conditional count model and clusters the
covariance by the declared panel variable. The sample first applies `if`, `in`
and complete-case selection. The time-series evaluator reads lags from the declared
panel and time keys before sample selection. Singletons are dropped first, then
panels with a zero outcome total. The table omits regressors that are constant
within each retained panel and omits factor base levels.

## Likelihood and covariance

For panel \(g\), let \(m_g=\sum_i y_{gi}\) and \(\eta_{gi}=x_{gi}'b\).
Conditioning on \(m_g\) removes the panel intercept. The remaining likelihood is
multinomial within each panel. See [Hausman, Hall and Griliches (1984), section 2](https://eml.berkeley.edu/~bhhall/papers/HausmanHallGriliches%20E84.pdf).

```text
p_gi = exp(eta_gi) / sum_j exp(eta_gj)
ll_g = log(m_g!) - sum_i log(y_gi!) + sum_i y_gi log(p_gi)
mu_gi = m_g p_gi
S_g = sum_i x_gi (y_gi - mu_gi)
H = sum_g sum_i mu_gi (x_gi - xbar_g)(x_gi - xbar_g)'
xbar_g = sum_i p_gi x_gi
V = H^-1 (sum_g S_g S_g') H^-1
```

The multinomial constants are kept in the likelihood. Starting from zero slopes
reproduces Iteration 0 in all 41 witnessed fits in the open case. Subtracting a
within-panel reference row and scaling each design column conditions the solve.
Coefficients and covariance are transformed back to the original units. The fit
uses the shared [Newton step and stopping rule](logit.md#step-rule-three-were-tried) and reports the
last iterate. Expansion doubles the increment from 1/8. Stopping requires both a
relative likelihood move below 1e-7 and a scaled gradient below 1e-5.

The panel-cluster sandwich uses a factor of 1. Multiplying it by \(G/(G-1)\) or
\(N/(N-1)\) changed printed standard errors in the author-log checks. The Wald
statistic tests the slopes with variances above the numerical rank tolerance of
\(V\) in original units, and uses that rank as its degrees of freedom. The engine
requires that the supported slope count agree with the rank. The checks cover
the observed scale imbalance where one slope remains in the coefficient table
but falls outside the Wald restriction.

## Independent Poisson fit

We fitted the open case's first model by sparse iteratively reweighted least
squares in SciPy. The design adds one intercept dummy per retained panel and
uses the unconditional Poisson likelihood. The covariance clusters the full
GLM scores by panel, then reads the slope standard errors from the resulting
sandwich. The fit used one dummy per retained panel and all 21 slopes. The IRLS
stopping threshold was a maximum coefficient update of 1e-10 in the scaled
design. The two algorithms agreed to the following tolerances at their
respective stopping points.

| Quantity | Largest absolute difference | Largest relative difference |
| --- | ---: | ---: |
| Coefficient | 1.904e-9 | 2.067e-9 |
| Standard error | 4.538e-11 | 7.199e-10 |

The independent fit checks the first model's slopes and covariance. The
author-log replay checks all 41 iteration traces, headers, notes and tables
line by line. That includes fits where zero counts in some factor levels drive
coefficients toward a boundary. The shared stopping rule reports a finite
iterate for those fits.

## Replay and scope

The open case `dv-51WMNS-replication` reaches 15 `xtpoisson` blocks in its
unmodified do-file. All 15 match the authors' log. The next stop is
`quietly levelsof` in the appendix. A diagnostic run supplied the panel count
independently and reached `putexcel set`.

The command supports unweighted `fe vce(robust)` with the shared factor-variable
parser and lags. Other model types, covariance options, weights, offset and
exposure, and unwitnessed cross-column collinearity are unsupported. Stored
results include the fitted slopes, their covariance, the sample, observation
count and final log pseudolikelihood. Matrix-language and estimator-specific
postestimation have no implementation here.
