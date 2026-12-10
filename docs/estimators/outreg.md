# outreg

The engine supports one-column coefficient tables from an unweighted robust
`regress`. It can print and store a one-row table, append formatted rows to a
stored table, and replay a saved table to the console and a Word-readable RTF
file with a `.doc` extension.

```stata
outreg, keep(exposure) rtitle("Example group") stats(b) noautosumm store(item) starlevels(8 4 2) starloc(1)
outreg, replay(report) append(item) ctitles("", Estimate) store(report) note("")
outreg using summary.doc, replay(report) replace
```

The first call reads the coefficient and its standard error from the active
fit. The two-sided Student t tail uses the fit's residual degrees of freedom.
A star is earned by falling strictly below its percentage cutoff. The
coefficient is formatted to three decimals and keeps the sign when a small
negative value rounds to zero. The first display has a legend for the
three cutoffs.

A stored coefficient table contains rendered cell text, headings and the note. Appending
originally formatted rows preserves their stars even after another regression
runs. Storing under an existing name silently replaces the previous table.
If the replay name is absent, the append form warns using the append name and
starts with the appended rows. A missing append source or a missing replay
source on export is an error. The append form takes an empty stub heading,
one value heading, and an empty note. The RTF keeps an empty note paragraph.

Console star alignment follows frmttable's cell centring. The package prints
each cell as SMCL `{center w:cell}`, where the cell text includes its stars and
`w` is the longest cell in the column plus two; the SMCL manual puts the odd
space on the right of the text. So a starred cell is centred as the text
`number+stars`: its decimal point moves left by the difference between the two
centring offsets, the stars hang to the right, and the row's total width does
not change. Two stars are witnessed (eight displays of one open case, always one
column left of the unstarred rows above and below it); zero stars are witnessed
(84 displays), and a transcription of the package's display code with this rule
reproduces both witnessed layouts byte for byte. One and three stars are not
witnessed. The engine applies the same rule, which moves the number by 0 or 1
column for one star and by 1 or 2 for three, depending on the parity of the
field. Nothing is refused for them, because the cell text, the stars and the RTF
cells do not depend on it. The first log with a one- or three-star cell either
confirms this or becomes a new open case. The RTF output is not affected: its
decimal tab handles the shift.

In the appended display the row's own text is what is centred, so a sign or a
second integer digit changes the parity. The field width there is inferred: the
witnessed log fits a field of the typed title plus two, with the title's
trailing space kept; the engine parses the title without that space and uses
its length plus three. Other `ctitles()` texts are not witnessed.

The RTF column widths use 168 twips per character of the longest entry in each
column. The decimal tab centers the span needed for the rendered values in
the numeric column. The header and first data row have top borders. The
last data row has a bottom border. The deposit's extra width in the value
column and differing decimal-tab distances have no consistent justification
in the open evidence. The engine uses its own width and tab rules for those
details and checks cell content independently of layout.

These forms come from open Dataverse package
`doi:10.7910/DVN/YVFD9A` (script 6385733, log 6385734, table files
6385759, 6385756, 6385739 and 6385715). In a diagnostic replay with the
needed loop syntax available, the four written RTF tables had the same 88 body
cells and eight header cells as the deposit. The comparison covers printed
text, including stars and the sign of rounded zero.

The matrix route starts with `frmttable`. It takes a matrix of
nonnegative, nonmissing numeric columns with default row and column names.
Use one `f` format per column and leave decimal precision at its default.
The engine formats each stored double to two decimals. All columns must
have the same maximum printed width and their padded widths must fill the
line. The formatted cells are stored under the given name.

Replay that snapshot with `outreg using` and the `plain`, `nocenter` and
`replace` flags. Supply an empty note, two title rows with an empty stub,
and first-row spans covering adjacent column pairs, so the stored table
needs an even number of columns. The second title row
adds a heading over an empty final column. The console lays out the two
panels using the stored cell strings. The RTF writer retains those strings,
the blank stub and last column, and the requested heading spans.

This route follows the matrix display and balance table in the same open
Dataverse package (script 6385733, log 6385734, table file 6385727).
The export comparison covers cell text and order, with the engine's own
RTF geometry. The matrix route refuses overwriting a file or storing over a
used name. A replay with a missing or incompatible snapshot also refuses.

Other estimators, multiple retained coefficients, additional statistics,
horizontal merging and other layouts are outside these forms. Unsupported
calls preserve the dataset and saved tables.
