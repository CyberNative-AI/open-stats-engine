# outreg2 Word tables

The supported form uses a local filename and the current unweighted clustered
`regress` fit. Specify `word`, `lab`, `bd()`, `sd()`, `rd()`, `alpha()`,
`symbol()` with marks `**`, `*`, and `+` in that order, and one of `replace`
or `append`. Each precision takes a digit from 1 to 9. The writer applies
the increasing alpha thresholds to the two-sided t probability from the
stored coefficient, covariance diagonal and residual degrees of freedom.
It then formats the displayed numbers.

A filename without an extension gets `.rtf`. Replace writes one model column.
Append requires an intact table written by this command and adds one column on
the right. An absent term gets a blank coefficient and standard-error cell in
that model's column. Omitted terms do not get coefficient rows. Observations and
R-squared come from the corresponding fit in each column. Successful writes
print the output filename followed by `dir : seeout`.

Two note lines follow the footer rows, as outreg2 writes them for this form:
`Robust standard errors in parentheses`, then the significance legend, for
example `** p<0.01, * p<0.05, + p<0.1`. The legend lists the marks with the
`alpha()` levels as typed (a leading `.` becomes `0.`). Only the replace call
writes the notes; an append keeps them unchanged even if its own `alpha()`
differs, while its marks still use its own levels. `alpha()` levels must be
plain decimals. `nonotes`, `addnote()`, `title()` and `ctitle()` are not
supported, and no topic header is written. A table written by an earlier
version of this writer is refused on append; run `replace` again.

Placing the two note lines as paragraphs after the table is our layout. The
note text follows the outreg2 source, but no outreg2 RTF file we have read
shows where the notes go.

Two heading rows head the table: the model numbers, then `VARIABLES` over the
dependent variable of each column. With `lab` the column shows the dependent
variable's label, or its name when the label is empty. The title is stored
with the column for later appends. A label that is not printable ASCII is
refused.

This heading order (model numbers, then `VARIABLES` over the titles, with the
two rules) is read from the outreg2 source (ado l.6262). It has not been
compared with a real outreg2 Word file. When one outcome is fit per subgroup,
every column shows the same name.

The engine's layout uses numbered model columns, canonical coefficient names
with `lab`, a parenthesized standard error beneath each estimate, and separate
footer rows. Stable coefficient names identify the same term across models.
The saved file retains the displayed columns for append in a later session.
Use separate destinations for simultaneous sessions. A table can be opened and
edited in a Word-compatible reader after its last append.

# outreg2 text tables (without `word`)

Without `word`, `outreg2 using NAME` writes an engine-owned tab-delimited
text table, `NAME.txt`. With `excel` it also writes `NAME.xml`, a
SpreadsheetML workbook with the same cells, all stored as text. This layout
is ours. No open package ships an outreg2 text or XML file, so it is not a
copy of outreg2's file. The console lines are what open logs show, and they
are what the scorer compares:

- default form: one line, `dir : seeout`;
- with `excel`: the file name as typed (a backslash is kept) plus `.xml`,
  then `dir : seeout`.

Census count, 12-06: 178 default-form calls in 6 packages print only
`dir : seeout`, and 120 `excel` calls in 6 packages print the name plus
`.xml` first. No open log shows a different shape for these forms.

Supported: a stored `regress` fit (any VCE, with or without weights, with
time-series operators), `dec()` from 1 to 9, `ctitle()`, `nocons`, `excel`,
`sortvar()`, `asterisk()` with the single argument `se`, and exactly one of `replace` or `append`. The name is relative to the
working directory. It may have subdirectories, separated by `\` or `/`,
and the directory must already exist. A name without an extension gets
`.txt`, and `.txt` is the only extension accepted. With `excel` the name
must be unquoted and have no extension, because no open log shows the echo
for the other forms.

Cells:

- Each coefficient row holds the estimate from `e(b)`, rounded to `dec()`
  places. The row under it holds the standard error, `sqrt` of the diagonal
  of `e(V)`, in parentheses. Rounding is the correctly rounded decimal of
  the stored double, with exact ties to even (C `printf`). A negative
  estimate that rounds to zero keeps its sign (`-0.000`). A zero stored as
  `-0` prints `0.000`.
- Stars use the two-sided t probability with `e(df_r)` degrees of freedom:
  `***` p<0.01, `**` p<0.05, `*` p<0.1. These are the conventional levels
  that outreg2's help describes as its default. A p-value equal to a level
  gets no star at that level.
- `asterisk()` with the argument `se` puts the stars after the standard error, e.g. `(0.123)***`,
  instead of after the estimate. Other `asterisk()` forms are refused.
- `nocons` leaves out `_cons`. Omitted (collinear) terms get no row. The row
  name is the coefficient name as stored, e.g. `L3.x`.
- `ctitle()` is the column title, taken verbatim after one layer of double
  quotes. A comma does not split it. A tab in the title is written as one
space, because a cell of a tab-delimited table cannot hold a tab. Without `ctitle()` the title is the
  dependent variable's name. A title must be printable ASCII.
- Footers: `Observations` (`e(N)` with thousands commas) and `R-squared`
  (`e(r2)` at `dec()` places). Then two note lines:
  `Robust standard errors in parentheses` when `e(vcetype)` is `Robust`
  (robust and cluster), otherwise `Standard errors in parentheses`, then
  the star legend.

Row order: on `replace`, the fit's coefficient order with `_cons` last. On
`append`, the rows already in the table keep their order and new terms go
before `_cons`. `sortvar(varlist)` then moves the named coefficients to the
top, in the order typed. `l.x` and `L1.x` both name `L.x`, a repeated name
counts once, and a name with no row in the table is skipped. The other rows
keep their order after them, and `_cons` stays last. The order is read
back from the file, so a later `append` without `sortvar()` keeps it. A
`sortvar()` name that is not a variable in the data is refused.

`append` reads back only a table that this writer produced. It parses the
file strictly and requires that re-rendering the parsed cells gives the
same bytes. It adds one column on the right. Earlier rows stay in order, and
new terms go before `_cons`. A table edited into another layout is refused.
A hand-edited number in an otherwise intact table is carried forward as it
reads. Appending a conventional-SE fit under a robust note, or the reverse,
is refused because one note line could not describe both. `append` on a
missing file is refused.

Refused until an open log settles them: `keep()`, `drop()`, `tex`,
`addtext()`, `addstat()`, `bdec()`, `sdec()`, `se`, `e()`, `sum`,
`title()`, `addnote()`, `asterisk()` other than `se`, `label`, `nonotes`, any
abbreviated option name, a missing `dec()` (outreg2's automatic digits), a
list of stored estimates (`outreg2 [m1 m2] using`), and any estimator other
than `regress`. A drive letter or a leading `\` keeps r(603). A path
outside the working directory, or a missing directory, is refused.
