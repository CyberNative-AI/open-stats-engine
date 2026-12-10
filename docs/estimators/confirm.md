# Format and confirm

`format varlist %fmt` updates display metadata for every selected variable after
checking the entire list. It keeps the stored values and storage types. The
existing wildcard, range and variable abbreviation rules apply. The supported
metadata includes fixed-point formats, automatic general formats,
comma-grouped general formats, string widths and the daily, weekly, monthly
and quarterly date families. A format with no renderer can still be saved in a
`.dta` file. The display-format column in `describe` reads the current metadata.

`confirm variable` checks the existing variable list. The `numeric` and
`string` forms also check storage type. `confirm new variable` checks that the
names are valid and unused, without creating variables. `confirm file "path"`
opens the exact resolved path for reading using the working directory and
any explicit path maps. It requires a regular file.

A successful check is silent and sets `_rc` to zero under `capture`. The
[open replication case](../../tests/cases/open/dv-51WMNS-replication.json)
witnesses silent successful variable checks. The captured failure codes below
come from the [public confirm reference](https://www.stata.com/manuals/pconfirm.pdf)
and the engine's existing variable and path rules.

| Captured condition | `_rc` | Evidence |
| --- | ---: | --- |
| Wrong storage family, missing typed argument or invalid file specification | 7 | Public reference, no author log yet |
| New name already in use or repeated in the same list | 110 | Public reference for an existing name, same engine code for a repeated name, no author log yet |
| Missing variable or ambiguous abbreviation | 111 | Public reference for a missing variable, existing variable resolver for an ambiguous abbreviation, no author log yet |
| Invalid variable name | 198 | Public reference, no author log yet |
| File absent at the resolved path | 601 | Public reference, no author log yet |
| File cannot be opened or resolved as a regular file | 603 | Public reference and existing path resolver, no author log yet |

The implemented failures have no witnessed uncaptured message, so the engine
stops with Unsupported when a failed check is outside `capture`. Other
`confirm` forms and options also stop with Unsupported, including under
`capture`.

`summarize` uses its standard statistics layout and refuses the `format`
option when it would print. The [public summarize reference](https://www.stata.com/manuals/rsummarize.pdf)
documents that distinction. `export excel` follows the workbook rule in
[xlsx.md](xlsx.md): a numeric cell holds the stored number and a text cell the
string, so fixed, comma, general and string display formats pass through
unchanged. Any other format, such as an exponential format read from a `.dta`
file, stops the export before it changes the workbook.

`confirm file` with an unquoted name stops with Unsupported. Every use in the
census quotes the name, and the unquoted spelling is not parsed yet.
