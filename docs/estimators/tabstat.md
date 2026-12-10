# `tabstat`

## Grouped

`tabstat score [if] [in], by(cohort_code)` prints the mean of a numeric variable
for each distinct integer group code. A single summary variable puts the statistics
in columns in the requested order. With several summary variables and one
statistic, each variable gets a column in varlist order. For example,
`tabstat score duration, by(cohort_code) stat(N)` counts observations separately
for each variable.

The available statistics are `N`, `mean`, `sd`, `semean`, `min`, `max`, and `sum`.
`semean` prints under the same heading as the ungrouped table and is the
sample standard deviation divided by the square root of *n*; a group with one
observation prints a missing value for it, as it does for `sd`. With several
summary variables as columns, `semean` is unsupported.
System and extended missing values are excluded separately for each summary
variable. A group's mean uses its nonmissing observations and its sample
standard deviation uses a divisor of *n* − 1. `if` and `in` pick the rows
first, through the engine's ordinary row mask: the groups, every group's row and
the `Total` row all use only those rows, and a group with no selected row gets no
row. A row whose group code is missing belongs to no group and is not in the
`Total` row. If the qualifier and the group codes leave no row, the engine
refuses. The `Total` row computes each statistic over the rows in the table. A group with no nonmissing
observations still has a row. Its count and sum are zero, and its mean,
standard deviation and extrema display `.`. A sample of one also has a
missing standard deviation.

Cells are right-aligned in 10-character columns. The default number format
is `%9.0g`. An explicit fixed-decimal `format(%w.df)` is supported for widths
1–10 and decimal counts 0–8 when the formatted result fits a cell. `N` always
prints as an integer.

Groups print in code order. The heading includes the grouping variable's
label when available. With value labels, each row displays the first 16
characters of its code's label. Every observed code must have a label. The
group column fits the widest of the group name, displayed group labels or
codes, and `Total`. It pads to at least 8 characters when variables are
columns, and when one variable has statistics as columns and the group has no
value labels. A statistics-as-columns table with value labels and a narrower
group column is unsupported: the open logs print it with no padding, and it is
not built. A group that the qualifier removes entirely is unsupported when its
label or code would have made the column wider.

The engine also refuses noninteger group codes, string variables,
group names or unlabelled group codes longer than 16 characters, and tables
that need a panel break no open log shows. A table wider than the line size
minus 10 columns splits into panels, each a whole table with its own group
column; the split is the column count that fits, and it is supported only at
the one line width where a log shows it, and only as two panels.

Variable column headers abbreviate a name longer than 8 characters as
`prefix~suffix`: the fewest trailing characters for which the prefix and
suffix pattern names one variable. Keeping two or more trailing characters is
supported only when they are all digits, and a pattern that only a name with
nothing between prefix and suffix matches is unsupported. A two-digit numeric tail stays whole when
no other variable matches its pattern. A name ending in three or four
characters of digits and an optional letter that nothing else matches, or in
five or more, is unsupported, because the open logs do not separate the
rules that would keep it whole from those that would not. A name whose
heading differs when the table's columns, rather than every variable in
memory, are counted is unsupported too. In MBPNVO, do-file line 139, the
headings of a 19-variable table follow this rule in two panels. Several
variables with several statistics,
`columns()`, weights, and additional options such as `save` (which also stores
results the engine does not keep) are
outside the supported grouped layouts.

- [AZEOHU](https://doi.org/10.7910/DVN/AZEOHU), author log file 2753813,
  lines 1594–1609, gives the grouped mean with statistics as columns.
- [MBPNVO](https://doi.org/10.7910/DVN/MBPNVO), author log file 7067232,
  lines 217–321, gives the variables-as-columns tables and the panel and
  abbreviation exceptions. The fixture checks all five source tables
  against the deposited observations and compares the engine's first four
  tables against the author log.
- [NNRVNC](https://doi.org/10.7910/DVN/NNRVNC), author log file 3015998,
  lines 50–61 and 561–709, gives the grouped table with `if`, with `semean`, and
  with a group code that is missing for about half of the selected rows. The
  private tests replay the six blocks on the deposited files; the five later
  commands end in `save`, so they are replayed without it.
- [29188](https://doi.org/10.7910/DVN/29188), author log file 2547059,
  lines 14098–14130, shows value labels, several statistic columns and fixed
  decimals. Its deposit omits part of the original data, so its log is used
  for layout evidence.

## Ungrouped, one row per variable

`tabstat varlist [if] [in], stats(list) columns(statistics)` prints one row per
variable and one column per statistic, in the order requested. `if` and `in`
select the observations through the engine's ordinary row mask, as the grouped
form does. A variable with a missing value is summarized on its
nonmissing observations in the selection, separately for each variable.

A table with a single variable and no `columns()` option prints the same layout.
Several variables without `columns(statistics)` print the statistics down the
side instead (next section). `columns(variables)`, weights, a `by`
prefix and every option other than the statistics list and `columns()`
(`format()`, `save`, `casewise` and the rest) are unsupported.

The statistics are `n` (printed `N`), `mean`, `sd`, `semean` (printed
`se(mean)`), `min` and `max`. The standard deviation divides by *n* − 1, and the
standard error of the mean is that value over √*n*. A selection with one
nonmissing observation has no `sd` or `semean`, and a variable with none prints
`N` as 0 and every other statistic as `.`. Any other statistic is refused by
name, because no open log prints it in this layout: `sum`, `count`,
`median`, percentiles and the rest. A list with one statistic or a repeated
statistic is refused as well.

Layout: the first column is 12 wide, right-aligned, with the usual
abbreviation for longer names, then ` |`. Each statistic is a column 10 wide
with its header right-aligned, and each cell is in `%9.0g`. The rule under the
header is 13 dashes, a `+` and 10 dashes per statistic; the closing rule is 14
dashes plus 10 per statistic. The first column's heading is the lowercase word
`variable` and the statistic names are lowercase except `N`, as in every open
log with such a table. The count, minimum, mean and maximum table with
`columns(statistics)` prints the same wording; until 2026-12-03 it printed a
capitalised heading from a newer release. A table wider than the line size minus 10 columns would
need a second panel and is refused. A result outside the numeric range is
refused rather than printed.

- [NNRVNC](https://doi.org/10.7910/DVN/NNRVNC), author log file 3015998,
  lines 15–31, 41–46, 67–73 and 1761–1767, gives the two-statistic layout with
  and without `columns()`, abbreviated names and the closing rule.
- [MBPNVO](https://doi.org/10.7910/DVN/MBPNVO), author log file 7067232,
  lines 379–405, gives the three-statistic layout with `sd` and `N` on the
  deposited file.
- [AZEOHU](https://doi.org/10.7910/DVN/AZEOHU), author log file 2753813,
  lines 1868–1881, gives the four-statistic rule lengths (`N`, `min`, `mean`,
  `max`).

## Ungrouped, several variables, statistics down the side

`tabstat varlist [if] [in], stats(list)` with two or more variables and no
`columns()` option prints one row per statistic and one column per variable, in
the order requested. `if` and `in` select the observations through the same row
mask, and each variable is summarized on its own nonmissing observations in the
selection. Only `n` (printed `N`, a whole number), `mean` and `sd` are built:
the open logs show those three rows in this layout, and they do not show the row
text of `min`, `max` or `semean`, so a list with one of those is refused by
name, as is a list with one statistic or a repeated one. A variable with fewer
than two observations in the selection would print a missing cell, which no open
log shows, and is refused.

Layout: the first column is 8 wide, right-aligned, headed `stats`, then ` |`.
Each variable is a column 10 wide, right-aligned, with its name as the heading,
cut to 8 characters the way the grouped table cuts it (`prefix~suffix`, from
the variables in memory; a heading that depends on whether the other variables
in memory are counted, or that two columns share, is refused). The rule under
the header is 9 dashes, a `+` and 10 dashes per variable; the closing rule is 10
dashes plus 10 per variable. Cells are in `%9.0g`. A table wider than the line
size minus 10 columns would need a second panel, which no open log shows in this
layout, and is refused. The capitalised wording with `format()` from a newer
release is a different table and is not built here.

- [MBPNVO](https://doi.org/10.7910/DVN/MBPNVO), author log file 7067232,
  lines 323–375, gives six tables of two to six variables with `if`, in the
  two- and three-statistic forms (`mean sd`, `mean sd N`), abbreviated headings
  and both rules.
