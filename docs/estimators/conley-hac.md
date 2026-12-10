# Conley spatial HAC

`ols_spatial_HAC` fits least squares through the origin. Include a column of
ones in the varlist to estimate an intercept. `reg2hdfespatial` absorbs the
panel and period effects from the response and regressors before fitting. Both
commands use the complete cases after applying `if` and `in`.

For each row, let the score be the fitted residual times the design row.
The covariance sandwiches the sum of weighted outer products of score pairs
between two copies of the inverse design cross-product. The engine obtains
the fit and the transformed scores by scaled QR. It processes spatial pairs
in period blocks and serial pairs in panel blocks. Each block includes both
pair orientations, and the final matrix is symmetrized.

## Distance and kernels

The distance in kilometres from row `i` to row `j` is
`hypot(111 * (lat_i - lat_j), 111 * cos(lat_i) * (lon_i - lon_j))`.
The cosine uses radians and the subtraction uses degrees. Longitude is used
as supplied. Supply coordinates on the same side of the longitude
discontinuity. In the same period, `ols_spatial_HAC` assigns weight one
through the cutoff and zero beyond it. `reg2hdfespatial` assigns
`max(0, 1 - distance / cutoff)`. Same-period pairs include the diagonal.

The serial term covers pairs in the same panel with a strictly positive
difference in their numeric time values, up to and including the lag
cutoff. Lag zero is the default.

The community code has two published revisions of the serial weight: the
historical `(1 - gap) / (lag + 1)` and, since a 2018 correction, the
Newey–West Bartlett `1 - gap / (lag + 1)`. Under the historical weight,
gap one gets zero and gap two gets a negative weight. Which one a do-file
gets depends on when its author installed the package, and nothing in the
do-file says so.

- `reg2hdfespatial` replays the historical weight, the only one an open log
  witnesses: H0TT9U runs 70 of its 84 spatial lines with `lagcutoff(2)`.
  A do-file run against the corrected revision gets different standard
  errors (by about `7.5e-3` on the first positive-lag witness table). A
  second witness from a log made after the correction would settle this.
  Until then, it stays recorded here as a known limit.
- `ols_spatial_HAC` has no witness that tells the two apart. In the open
  OLS tables, time steps are 100 and the lag cutoff is two, so no pair
  falls inside the cutoff. It runs when no panel pair has a time gap
  between one and the cutoff, and refuses otherwise.

The covariance has no finite-sample multiplier. Both tables use Student's
t with `N - K` degrees of freedom, where `K` counts the coefficients shown.
For all 28 fixed-effects tables the engine can estimate, the `N - K`
intervals are closer to the logged bounds. In the first fixed-effects table,
subtracting the absorbed degrees of freedom moves the bounds by about
`1.9e-5` each.

## Checks against the public log

The first OLS table in the [H0TT9U replication](https://doi.org/10.7910/DVN/H0TT9U)
matches both printed standard errors with uniform degree distance. Uniform
great-circle distance with a 6371 km radius changes the standard errors by
about `2.87e-4` and `3.39e-5`.

Bartlett degree distance matches the first fixed-effects table. Great-circle
Bartlett moves its standard error down by about `1.11e-5` and uniform
degree distance moves it up by `6.04e-3`. The second fixed-effects table
has a positive serial cutoff. Its first standard error matches with the
historical weights. Corrected Bartlett weights raise it by about `7.53e-3`.

The scratch replay matches 33 of the 84 case tables byte for byte after
line-ending normalization. Nine additional fixed-effects tables differ in
the final printed digits of standard errors or interval bounds. The engine
uses double-precision partialling. A trial that rounded residualized inputs
to single precision matched 32 tables. The replay refuses 41
designs with regressors exactly absorbed by the period effects. Several
author tables report standard errors of order one million for such terms.
One do-file line contains a wildcard absent from the data and different
from its author-log echo.

Every `reg2hdfespatial` block in that log ends with one more line after
the table: the author's working directory. The fixed-effects program
changes to a scratch folder and back, and changing folder prints the
directory, as `cd` does. The engine prints its own working directory there.
No `ols_spatial_HAC` block in the log has that line, and the engine prints
none. The replay above compared headers and tables only. The open rescore
compares whole blocks, so each fixed-effects table there differs from the
log in that one machine-dependent line until the matching rules set it aside.

## Independent calculation

The unit reference uses explicit panel and time indicator regressions for
absorption and an ordered double loop over observation pairs for the
covariance. It checks both commands at zero and nonzero serial cutoffs on
an invented unbalanced panel. Across the four comparisons, the largest
absolute coefficient difference is `1.39e-11` and the largest absolute
covariance entry difference is `1.54e-12`. The test also checks the estimation sample, named
estimate storage, and refusal of unwitnessed options and absorbed time
regressors.

Both commands store `e(b)`, `e(V)`, `e(N)`, and the degrees of freedom.
`eststo` stores these results. `esttab` currently refuses Conley models at
its model check because its output layouts have separate witness sets.

## Sources

- Conley (1999), spatial dependence and the nonparametric covariance estimator.
  [Journal of Econometrics 92, 1–45](https://doi.org/10.1016/S0304-4076(98)00084-0)
- Newey and West (1987), Bartlett weighting for serial dependence.
  [Econometrica 55, 703–708](https://doi.org/10.2307/1913610)
- Hsiang (2010), combined spatial and serial estimation for panel data.
  [Proceedings of the National Academy of Sciences 107](https://doi.org/10.1073/pnas.1009510107)
- Fetzer (2014), residualizing both fixed effects before the spatial HAC fit.
  [Author's write-up, archived feed](https://thiemo1.rssing.com/chan-10575811/all_p1.html)
- The independently written engine uses the open log to select the kernel
  and distance. The public community ado derivative was consulted for its
  account of the 2018 serial-weight correction and the distance scale.
  [Community implementation and revision note](https://github.com/Ramin001/reg2hdfespatial/blob/main/ols_spatial_HAC.ado)
