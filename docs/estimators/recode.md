# recode: `recode varlist (rule) [(rule) ...] [if] [in] [, generate(newvarlist) copyrest]`

**Status (2026-11-25):** implemented in `engine/ose/commands/recode.py`, tests `tests/unit/test_recode.py` and
`tests/unit/logderived/test_tab_logs.py::test_two_way_thousands_comma_qsukib`. Why now: `recode` is the first
unknown command in 41 of the 1,771 census Stata logs (`corpus/CENSUS.md`), and 1,557 `recode` echoes appear across
them. No open case reached it yet, so the open score does not move; held-out packages may.

## Evidence (open list only)

| Package (licence) | Log (file id) | What it fixes |
|---|---|---|
| QSUKIB (CC0 1.0) | study 1 log (7240999), study 2 log (7241004) | `generate()` message; label `RECODE of x` and `RECODE of x (label)`; value labels not carried; a rule to `.` counts as a difference. **Replayed on the package's own data:** all five difference counts equal the log; the four `tab` tables after the `pid_*` recodes match line for line. The labelled `gouge` table's counts match, but the log cuts a 24-character row label to 21, so `tab` now refuses row labels over 21 |
| JBOGC9 (CC0) | 3535358 | in-place message `(x: N changes made)`, `0 changes made` (one variable per command; one line per variable for several is recorded, not witnessed) |
| HNPXO1 (logs CC BY 4.0 per its LICENSE.txt) | 14443865 (2026 release) | thousands comma in counts of 1,000 or more |
| 27102 (CC0 1.0) | 2497858 | `generate()` on a labelled variable |

The 2023 and 2019 logs print counts of 1,000 or more without a comma. The engine prints the 2026 form; the
comma is a release difference for the matching rules, not for the engine.

## Semantics

- Rules are read left to right. **Each value takes the first rule that matches it**; a value one rule produced is
  not matched again by a later rule. (No open log tests a swap on data we hold; recorded, not witnessed.)
- A rule's left side: numbers, missing codes (`.`, `.a`–`.z`), ranges `a/b` (inclusive, nonmissing values in
  between, `min` and `max` allowed as ends), and the keywords `min`, `max` (the smallest and largest nonmissing value
  in the sample), `missing` (any missing code), `nonmissing`, and `else`/`*` (every value no earlier rule took,
  missing or not; only as the whole last rule). The right side: one number or one missing code.
- Values no rule matches are copied. In place, `if`/`in` limit the rows changed. With `generate()`, `if`/`in` need
  `copyrest` (rows outside the sample copied); without it the out-of-sample value and the count are unwitnessed.
- Count: rows where the new value differs from the source, missing codes compared by code.
- New variable: storage of the source, widened only as far as the values need (byte → int → long → float →
  double); the source's display format when the type is unchanged; label `RECODE of <name>` plus ` (<label>)` when
  the source has one; no value label. In place, a result that would need wider storage refuses.

## Unwitnessed choices (stated)

- `1 change made` (singular) in place; `1 differences` with `generate()`. Neither form of 1 appears in an open log.
- The new variable's storage type and format (no `describe` after a `recode` in an open log).

## Refused (Unsupported)

Value labels inside rules (`(1=1 "yes")`, 7% of census echoes); `prefix()`, `label()`, `test` and any other
option; `generate()` with `if`/`in` and no `copyrest`; rules without parentheses; varlist patterns and abbreviated
names; string variables; a decimal rule value on non-`double` storage; a range end that is a missing code; a label
over 80 characters.

## Census shape of the 1,557 echoes (echo text only; the census logs are not in this tree)

in place 60% · `generate()` 40% · several variables 29% · rule to missing 24% · rule from missing 21% · `if`/`in`
14% · ranges 13% · `else`/`*` 13% · value labels in rules 7% · `min`/`max` 1.5% · `copyrest` 0.7%.
