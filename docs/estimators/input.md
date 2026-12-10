# Inline numeric data

In a do-file, `input x y` reads one observation per data line until `end`.
Separate fields with whitespace. Blank lines and `*` comment lines contribute
no rows. Fields accept signed decimals, scientific notation, `.` and `.a`
through `.z`. Variables use the session's numeric default, `float` or `double`.

Use `input` on an empty dataset under `run`, `quietly`, or `capture`. The
engine checks every row before adding any variables. Visible row prompts,
explicit types, string data, options, and input into an existing dataset are
unsupported.

The [AZEOHU open case](../../tests/cases/open/dv-AZEOHU-DataGenerationAndResults.json)
uses `run` to call two helpers with inline numeric data and commented-out
rows. The published author log supplies the comparison for the calling script.
