# `pstest varlist, both label`

The balance display reads the `_treated`, `_support` and `_weight` that
`psmatch2` produces. It uses complete plain numeric covariates and the
common-support matching state. The unmatched sample uses every row with unit
weight. The matched sample uses rows on support with positive, nonmissing
weights. Matched treated rows each have weight one, and the matching
procedure gives the controls the same total weight. This implementation
only exposes the display. It preserves the dataset and the interpreter's
estimation and return state.

## Calculation

- For each group, the importance-weighted sample variance divides the
  weighted squared deviations by the sum of weights minus one. Both biases
  use the square root of the average **unmatched** group variance as their
  scale. Reduction uses the two unrounded absolute biases. The t statistic
  uses the pooled residual variance and the two group weight sums. Its
  degrees of freedom are the combined weight sum minus two.
- A variable containing only zeroes and ones contributes to mean and
  median absolute bias but is omitted from the variance percentage. For
  other variables, flag treated-to-control variance ratios outside the
  central 95% F interval. Each sample uses its treated row count minus one
  for both degrees of freedom.
- Fit a separate probit in each sample with the same weights. Retain the
  first independent covariates in varlist order, accounting for float
  rounding in collapsed indicators. Evaluate the log normal CDF of the
  signed index, solve its weighted score in scaled coordinates, and compare
  its likelihood with the sample's weighted intercept-only fit. Compute
  Rubin B and R from the fitted linear index's group moments. The summary
  computes mean and median bias after storing absolute biases as float.

The method is documented by [Leuven and Sianesi's versioned `pstest`
4.2.2 source in the community `psmatch2` 4.0.12 release](https://raw.githubusercontent.com/eleuven/psmatch2/26d1177b9e773c0ce523e8441631c7a9bc5a1961/versions/v4.0.12/pstest.ado).
The output witness is the open [HNPXO1 replication package](https://doi.org/10.7910/DVN/HNPXO1),
case `dv-HNPXO1-08_table8_psm_did`. The first display is its radius match.
An independent calculation on the admitted radius state matched all 150
numeric cells within half a printed unit, all 24 flags and all ten labels.
The invented mixed-covariate test derives both bias summaries by hand and
distinguishes the variance denominator from the count of displayed rows.
The invented weighted probit test compares the index and likelihood against
the analytic solution for a two-level saturated design.

The command refuses other options, sample restrictions, incomplete or
inconsistent matching state, a zero variance denominator for `%Var`, and
undefined moments or probit fits outside the supported finite range. It does
not implement a standalone `probit` command or `pstest` postestimation.
