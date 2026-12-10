# Conditional fixed-effects logit

`quietly xtlogit y x1 x2 [if] [in], fe` fits a binary panel model and
stores its estimates. A preceding `xtset` or panel `tsset` supplies the
group key. The command applies the row qualifiers, removes rows with
missing model variables or panel keys, then drops groups whose remaining
outcomes are all zero or all one. `e(N)` counts the rows in the retained
groups. The stored sample has one flag per row in the current dataset.

## Likelihood and standard errors

Conditioning on the number of positive outcomes in each group eliminates
its intercept. Given a group with `m` positive outcomes, the denominator
sums the weights of all `m`-row subsets. Each weight is the exponential
of the subset covariate sum times the coefficients. The implementation
uses covariate sums relative to the observed subset. Its log probability
is the negative log denominator in these coordinates. [Chamberlain, 1980](https://doi.org/10.2307/2297110)

The recursion tracks the log mass, mean and covariance for each reachable
subset size. At each row it combines the states that omit or include that
row with `logaddexp`. It forms the covariance from the two within-state
covariances and the difference of their means. The resulting negative
mean is the score and the covariance is the observed information. The
recursion uses the smaller outcome class by negating the covariates when
it conditions on the complement. [Gail, Lubin and Rubinstein, 1981](https://doi.org/10.1093/biomet/68.3.703)

A common within-group offset cancels. The implementation subtracts each
group's first row, scales the design columns across groups, then uses
Newton iterations with backtracking on the observed information. It
requires a log-likelihood change below `1e-10` and a Newton step
below `1e-8` in scaled coordinates. Coefficients and the inverse
information are returned in the original units. The covariance uses no
small-sample multiplier.

## Stored estimates and `estout`

The fit stores slopes and their full covariance, the sample and group
counts, the conditional log likelihood and the design rank. The model
has no intercept or residual degrees of freedom. `estout` uses the
normal distribution for stars on this model. The supported linear
fixed-effects fit uses its residual degrees of freedom. Each column
uses its own rank `k` and row count `N` for
`AIC = -2*ll + 2*k` and `BIC = -2*ll + k*ln(N)`.

The screen table uses the dependent variable as its stub when every
first equation bears that name. Other combinations use `main`. The
table treats linear fixed-effects first equations as unnamed and binary
logit first equations as named for the dependent variable. The mixed
table establishes the stub, while the individual panel equation names
are the engine's convention. Variable labels use the first 32 characters
as input to the existing 20-character abbreviation.

Only the quiet form is supported. The command refuses weights, factor
variables, additional options, nonbinary outcomes, nonidentified designs
and fits that fail the convergence checks. The printed command with an
explicit grouping variable shares this likelihood. [Printed conditional logit](clogit.md)

## Comparisons

- The invented three-pair example has slope `ln(2)`, standard error
  `sqrt(3/2)` and log likelihood `ln(4/27)`. Pooled logit with an
  intercept gives slope `ln(4)`. The conditional result also agrees
  after reversing the rows and shifting the covariate within each group.
- Direct subset enumeration checks the log mass, mean and covariance
  for a separate invented stratum with multiple positive outcomes.
- The original Table A3 script reaches the end of the do-file. Its 71
  table lines match the deposited log, including spaces, after
  normalizing line endings. Against an independent enumeration of the
  same subsets, the largest absolute differences are `8.96e-11` in a
  coefficient, `7.19e-12` in a standard error, and `1.43e-14` in the
  log likelihood, with bounds rounded up. [CC0 replication deposit](https://doi.org/10.7910/DVN/3ZVRIQ)
