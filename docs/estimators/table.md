# Frequency tables

`table v`, `table v if expression`, and `table v, by(g)` produce a
single frequency column in the legacy layout. An explicit `version` of
17 or later makes the engine refuse this command. With no explicit version,
the engine uses the legacy form.

The engine counts observations with nonmissing row values, and requires a
nonmissing group value under `by()`. It orders levels by their numeric
codes and displays the row value labels when defined. Grouped tables print
the same row levels for each group, leaving an empty cell where a level and
group have no observations together. The stub is at least nine characters
wide and grows to fit the longest observed row value text. A one-line
ungrouped title aligns right. A wrapped title, or the combined group and row
title, aligns left and wraps at word boundaries.

The layout comes from the December 2015 author log recorded in the
[AZEOHU open case](../../tests/cases/open/dv-AZEOHU-DataGenerationAndResults.json).
Log lines 28, 419, 441, 780, 809, and 901 show the numeric, grouped, sparse,
wrapped, widened, and filtered displays. The published log is the comparison
implementation.

Other options, additional variables, weights, string or fractional levels,
value-labelled groups, and `if` combined with `by()` are not implemented.
Frequencies of 1,000 or more, display formats outside the witnessed layout,
and headings or stubs that would require unwitnessed wrapping are refused.
