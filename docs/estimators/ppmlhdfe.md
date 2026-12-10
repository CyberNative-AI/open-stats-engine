# Poisson regression with absorbed effects

The supported form is a quiet fit with grouped first lags, two absorbed
variables, two cluster variables, an optional `if` qualifier and optional
`d(newvar)`. The margins lag grid evaluates expected counts over the estimation
sample and saves the grid. The plot command uses the estimates and intervals
from the in-memory results. The saved grid is an engine document with a `.dta`
suffix and cannot be loaded as a dataset. Saved plots are SVG documents stored
with a `.gph` suffix.

## Estimation and inference

The complete-case sample includes the outcome, lags, effects and cluster
variables. After the qualifier is applied, remove singleton observations
and groups with no positive outcomes until neither rule removes more rows.
A separating direction has to vanish on the positive-outcome rows. First
check that these rows identify every slope after partialling out the
effects. Then link the two effect groups for each row. Positive outcomes
give edges in both directions and require equality of the corresponding
effect potentials. Zero outcomes give edges in one direction and require
an inequality. If each connected component is also strongly connected,
its directed paths force equality everywhere and rule out separation.

The command refuses samples where the positive outcomes alone leave
slopes unidentified. Some such samples could still have overlap.
Allowing them needs a certificate for those slopes and a matching
numerical witness.

The fit uses iteratively reweighted least squares. With linear predictor
`eta`, expected count `mu = exp(eta)` and outcome `y`, the working outcome
is `z = eta + (y - mu) / mu`. The shared HDFE projection runs on the working
outcome and the slopes in square-root-weighted coordinates. Weighted least
squares on the residualized columns updates the slopes. The absorbed
component gives the updated predictor. The iteration checks the relative
change in deviance against 1e-8 and continues until the change in the linear
predictor is below 1e-8. A failed fit stops before it stores a result.

The fitted absorbed component is `eta - x b`. Its mean under weights `mu`
is the intercept. `d()` saves the centered component for observations in
the estimation sample. Other rows contain missing values.

With original slope matrix `x` and weighted partialled slopes `x_tilde`,
the covariance design is `[x_tilde + weighted_mean(x), 1]`. The bread is
the inverse weighted cross-product. The meat uses scores `(y - mu) X*`,
summed within each cluster and within each joint cluster. Add the first
two cluster meats and subtract the joint one, then apply `G / (G - 1)`
for the smaller cluster count. Perform the covariance calculation in
the basis that divides each slope by its unweighted estimation-sample
standard deviation (sample denominator, floor 1e-3). The intercept
scale is 1. Set negative covariance eigenvalues to zero before
converting back to the original units.

At each assignment to a lag, the predictive margin is the mean of
`exp(x(a) b + _cons + d)`. The delta method holds `d` fixed. The gradient
is the column means of `mu(a) [x(a), 1]`. Confidence intervals and tests
use the standard normal distribution. The equivalent grid after a linear
regression averages the linear predictor and uses the fit's residual
degrees of freedom for t inference.

The IRLS algorithm and convergence criterion come from [Correia,
Guimarães and Zylkin (2020), *The Stata Journal*, 20(1), 95–115](https://doi.org/10.1177/1536867X20909691)
and the [author's command reference](https://scorreia.com/help/ppmlhdfe.html).
The joint intercept and covariance basis follow formulas from the MIT-licensed
community packages [ppmlhdfe 2.2.0 source](https://github.com/sergiocorreia/ppmlhdfe/tree/37353d4e)
and [reghdfe, November 2019 source](https://github.com/sergiocorreia/reghdfe/tree/edc2a031)
and [December 2019 source](https://github.com/sergiocorreia/reghdfe/tree/2c702252).

## Checks

The independent dense Poisson GLM with explicit effect indicators uses an
invented panel and groups cluster influences separately. The largest
absolute differences were 3.28e-14 for coefficients, 2.43e-14 for
covariance and 5.19e-12 for the saved effects. Finite differences check
the margins Jacobian. A test also checks that repairing the covariance
in raw units changes the printed SE digits.

The covariance controls for the first open 3KKGGB grid give these
matches against the 17 printed rows.

| Multiplier | Eigenvalue repair basis | SE | z | CI low | CI high |
|---|---|---:|---:|---:|---:|
| `G/(G-1)` | Standardized slopes and intercept | 17 | 17 | 17 | 17 |
| `G/(G-1) × (N-1)/(N-K)` | Standardized slopes and intercept | 0 | 13 | 0 | 0 |
| `G/(G-1)` | Original units | 0 | 0 | 0 | 0 |
| `G/(G-1) × (N-1)/(N-K)` | Original units | 0 | 0 | 0 | 0 |

The engine matches 101 of 102 numeric cells exactly in the line 106
grid. Row 8, lag setting 7, is the approximate match. The raw engine
mean is about 0.130324250408, approximately 4.08e-10 above the
0.13032425 rounding boundary. It prints `.1303243`. The published
log rounds to the adjacent lower value. The ordinary conformance score credits the grid
and the strict score records the difference.

The first three PPML and regression pairs have printed witnesses. In
the fourth PPML fit, the positive-outcome design leaves three slope
directions unidentified. A diagnostic on the full design found no
separating direction, but both the converged covariance and the
last working-weight covariance missed published digits in that fit's
margin grid. Those samples remain unsupported.
