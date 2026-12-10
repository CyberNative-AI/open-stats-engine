# Weighted summaries

Each variable uses its own sample after the command applies `if` and `in`.
Rows with missing values or missing or zero weights do not contribute.
Negative weights and fractional frequency weights produce errors.

Let N be the count of usable rows, W the sum of the raw weights, and m the
weighted mean. For analytic weights, normalize the weights to sum to N.
Divide their weighted sum of squared deviations from m by N − 1. This is
equivalent to multiplying the weighted mean of squared deviations by
N / (N − 1). The analytic weight calculation follows the
[summary statistics FAQ](https://www.stata.com/support/faqs/statistics/weights-and-summary-statistics/).

For frequency weights, each row represents as many identical observations
as its weight says. The mean is the mean of these repeated observations,
and the sample variance uses divisor W − 1. The engine computes these
directly from the counts. It does not allocate the expanded dataset.
The standard deviation is the square root of the variance where the
sample size exceeds one.

For both weights the raw weight total is `r(sum_w)` and the raw weighted
total is `r(sum)`. The sample size in `r(N)` is N for analytic and W for
frequency weights. Within a `by` or `bysort` summary, the engine computes
each group's results separately and retains the last group's results.

The tests compare the analytic result with a Python `math.fsum` raw-second-
moment implementation and the frequency result with a list that repeats
the observations. Both use relative tolerance 1e-12 for mean and standard
deviation. The open author-log cases pin the analytic-weight table
(Harvard Dataverse R7RYIV) and grouped summary output (HNPXO1).
Frequency-weight calculations have an independent numerical check and
are available through `meanonly` or `quietly`. Weighted `detail` and probability
weights are unsupported.

Importance weights support `quietly summarize x [iw = w] [if] [in]` with one
explicit numeric variable and no options. It returns `r(mean)`, the
weighted mean sum(w x) / sum(w), and nothing else: `r(N)`, `r(sum_w)`, `r(sum)`,
`r(Var)`, `r(sd)`, `r(min)` and `r(max)` have no reference output, so reading one
stops the run. Zero weights add nothing to either sum; a missing or negative
weight on a usable row, a sample without a positive weight total, a printed table,
`detail`, `by:`, and arithmetic outside the supported numeric range all stop.
The mean was checked against the
deposited Figure A2 of HNPXO1: ten covariates, 1,003 unequally weighted controls,
marker positions equal the do-file's importance-weighted means to 0.0011 percentage
points, and the unweighted means miss every row by 7 to 21 points.
The test compares against a `math.fsum` reference and against the analytic-weight
mean above at relative tolerance 1e-12.

Printed analytic summaries follow the R7RYIV table at line size 117.
Printed grouped summaries follow the HNPXO1 table at line size 80, with one
unlabelled integer grouping key and one unweighted summary variable.
Ungrouped analytic and frequency summaries can also return results without
printing. Use `quietly` to compute grouped results without a group header.
Other new layouts return Unsupported, including displayed frequency weights,
custom formats and separators, and tables with fewer than two usable
observations in a row. The implementation prepares the full displayed
summary before printing so an unsupported row leaves no partial table.

## sd of equal values (2026-12-02)

`summarize` (`moments`) and `egen sd()` (`_sd`) give exactly 0 for a group whose values are all equal. That rule came from
exact arithmetic (2026-11-25), not from a log. `collapse (sd)` dropped it the same day on a log witness (UYWSDC l.1935,
`docs/estimators/collapse.md`). Four more packages show sd dust in summary rows. What each one is:

| Package, log (Dataverse file id) | Row | What the variable is | Case |
|---|---|---|---|
| NNRVNC file 3015998, l.2620-2629 and 2812-2822 (CC0) | two-group `ttest ... if ..., by()`: three groups print nonzero se/sd dust (1e-16 to 1e-15); the 8-row group prints 0 | Rebuilt from the package's own `.dta`: 8 bit-equal doubles in the group that prints 0; the other three groups hold 2, 4 and 2 distinct bit patterns (last bits differ) | Values differ. The engine already prints all six cells digit for digit. Equal-values rule not involved. |
| MTF8BY file 14373272, l.129-156 (CC0) | `summarize ..., detail` of three absolute-difference variables: sd dust from 1e-17 to 1e-14 | `abs(rebuilt - provided)`. The log's own percentiles show distinct values in each variable | Values differ, by the log's own text. Not rebuildable: the rebuilt panel is the authors' local rerun and is not in the package. Digits not reproduced; the form is tested on a stand-in. |
| EWWOIP file 14012309, l.146 and 1367 (custom terms; text only) | `summarize` of a row-sum variable: about 200 thousand observations, sd dust near 1e-16, min 1, max 1 | Row sum of four random shares. `min`/`max` print 3 digits, so "1" does not say the values are bit-equal. A constant 1.0 gives exactly 0 under any order (the sum of integers is exact) | Not shown to be equal values. No data; not tested beyond this note. |
| 8RHZR1 file 7440294, l.1630-2680 (CC0, no data) | 49 `sum x, d` blocks of a constant variable, N from about 14 thousand to about 1.9 million | 47 print sd 0 and skewness, kurtosis `.`. Two (l.1674 and l.1871) print sd dust with skewness -1 and kurtosis 1. That pair is what equal values give when the printed mean is off the value by one unit in the last place; both sds are exactly that unit (2^-55, 2^-57) | Equal values, mean one ulp off in 2 of 42 non-integer blocks. Contradicts the engine rule in those two blocks. |

**No summation order reproduces 8RHZR1.** The exact double of each constant is not published, so no order can be checked
digit for digit; each was tested on random doubles within the printed digits, for every non-integer block's N:

- plain two-pass in data order (the `collapse` rule; left-to-right sum, `x - mean`): predicts dust in 42 of 42 blocks,
  observed 2. Rejected.
- numpy pairwise `np.mean`: predicts dust in about 30 of 42. Rejected.
- running (provisional) mean update: gives exactly 0 in every block, observed 2 dust blocks. Rejected.
- a sum rounded once to a double and then divided by N (`fl(fl(N*v)/N)`): always off by exactly one ulp when it is off,
  which matches both dust blocks, but predicts about 4-5 dust blocks, observed 2. Not rejected and not confirmed: with a Poisson mean of 4 to 4.5,
  2 or fewer dust blocks has probability 0.17 to 0.24, so the count cannot rule it out. It is the first candidate
  for the next witness.

The brief says to stop here and not fit a constant. The equal-values rule stays: it gives the logged 0 in 47 of 49
blocks, the 12-value 0.757 case is a `collapse` witness only, and no candidate order beats it. Revisit when a witness
publishes the constant's bits (a `.dta` or `format %21x` / `display %21x` print of it).

Tests: `tests/unit/logderived/test_sd_order_logs.py` (plain-Python references: sequential two-pass, exact `Decimal`
arithmetic, merged group statistics). The NNRVNC variable is held in the test bit for bit, so the file sits with the
other log-derived tests.

**Two other defects these logs show, outside this brief's files:**

1. `ttest` combined row (`engine/ose/commands/ttest.py`, `_mean_row` over all rows): in both NNRVNC blocks the engine's
   combined se/sd differ from the log's. The log's cells are what the groups' n, plain-double mean and sum of squares
   give when merged (mean = sum of n_g m_g over n; SS = sum of SS_g + n_g (m_g - m)^2); a plain sum over the rows in any
   order gives the engine's value (100,000 shuffles). Strict `xfail` in the test file.
2. `fmt.gnum` strips the trailing zero of an exponent-form mantissa. Every exponent cell in the four logs (67) prints
   three mantissa digits (form `d.dde-NN`, trailing zero kept); the engine prints two when the last is 0. Strict `xfail`.
   Also: `ttest` refuses a `by()` variable with value labels; NNRVNC's log prints the labels as the group names.
