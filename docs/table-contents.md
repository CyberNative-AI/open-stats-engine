# Visible legacy table means

`table group, c(mean first mean second)` displays one row per nonmissing
numeric group, in ascending order. Each mean uses all nonmissing observations
for its own variable. The requested order determines the column order.
`contents()` is also accepted. The command leaves the dataset unchanged.

The display uses the existing `%9.0g` formatter. Every content column shares
one field width, the longest `mean(name)` heading or 10, whichever is larger,
with one space after the bar and two between columns. The open logs (63 blocks,
two packages) fit that rule and also a rival one, the longest heading or the
widest cell plus one. The two agree whenever a heading has 10 or more
characters; when they disagree the command refuses.

A mean of a float-stored variable is computed in double precision, then rounded
to float storage precision before display. The accepted NOAA witness includes
four cells that distinguish this rule from direct display of the
double-precision mean. For byte, int and long sources the open logs do not show
which rule applies, so a cell displays only when both give the same text
(eight 5s and one 10 give 5.555556 and 5.555555, and refuse). Empty cells are
blank, as documented in the legacy manual.

The renderer supports unlabelled numeric levels, single-line headings that fit
the 9-wide stub, and variable names of 8 characters or fewer. It refuses double
sources, string variables, value-labelled rows, means outside `[0, 100)`,
multiple grouping variables, weights, other statistics, and additional table
options. The existing quiet contents and frequency forms retain their paths.

[Stata 13 table manual](https://www.stata.com/manuals13/rtable.pdf) ·
[Open NOAA replication archive](https://doi.org/10.7910/DVN/9SGB7P)
