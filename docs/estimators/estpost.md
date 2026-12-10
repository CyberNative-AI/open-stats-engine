# `estpost tabstat` summary statistics

The engine supports `estpost tabstat varlist [if] [in], statistics(N mean sd min max) columns(stat)`.
Each variable uses the observations selected by `if` and `in` that have a
nonmissing value for that variable. The table shows the count, arithmetic mean,
sample standard deviation with divisor *n* − 1, minimum and maximum.
An empty column has count zero and missing moments. One observation gives
a missing standard deviation.

The engine shares the unweighted moments calculation with `summarize`.
It posts `e(count)`, `e(mean)`, `e(sd)`, `e(min)` and `e(max)` as
one-row matrices with the original variable names as column names.

The Appendix replay for [EX9SDT](https://doi.org/10.7910/DVN/EX9SDT) pins the
table layout, including the wrapped variable list and abbreviated row labels.
The unit test compares the calculated mean and standard deviation against
Python's standard-library `statistics` module on invented data with different
samples for the two variables.

Other `estpost` subcommands, weights, `by()` and `by:`, other column
layouts, and statistic subsets or reorderings are outside the supported form.
The matrix table requires numeric variables with distinct ASCII row labels
after abbreviation.
