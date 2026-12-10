# Appendix workbooks

The engine writes a SpreadsheetML workbook with one worksheet part per sheet.
Text cells use inline strings, including strings that begin with an equals
sign. Numeric cells store a round-trippable decimal representation of the
in-memory double. Missing values become blank cells. The sole additional
style is bold. Dataset display formats do not change stored numbers: a
numeric cell carries no number format from `%6.3f` or `%9.0g`, and no author
workbook in an open package shows otherwise (decided 2026-11-25).

A `putexcel set` call selects an output file and sheet. Its replacement
takes effect with the first successful cell assignment, and it overwrites a
file of that name left by an earlier run. Later assignments
update the selected sheet. `export excel` can add a sheet to a workbook
created in the same interpreter. It writes variable names in the first row
and leaves the earlier sheets intact. Each write stages a complete workbook
beside the destination and installs it only after serialization succeeds.

The published replication log witnesses the delayed replacement note and
the save messages. The worksheet bytes are generated output. Adding a
sheet to a workbook from an earlier run, export to a sheet already in the
workbook, and export of value-labelled or date-formatted variables (which
are not written as their stored numbers) are outside the observed forms. The engine refuses those cases and a destination
whose digest changed since the engine wrote it. Other options, formulas,
and importing spreadsheets are unsupported.

Quiet `levelsof` before the workbook setup collects sorted, unique values
from one variable into a local macro. It skips missing values and uses
compound quotes around string values. Fractional and large numeric spellings
and the printed, non-quiet form remain unsupported.
