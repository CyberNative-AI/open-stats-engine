# decode

**Status (2026-12-03):** implemented in `engine/ose/commands/data.py` (`cmd_decode`, after `encode`); tests in
`tests/unit/test_decode.py`.

## What is built

| Form | Result |
|---|---|
| `decode v, generate(new)` (`gen`, `g` and other abbreviations of `generate`) | adds string variable `new`: each row holds the text that `v`'s attached value label gives its value; prints nothing |

- **Missing rows.** A row where `v` is missing (`.` or `.a` to `.z`) gets `""`. Witness: a public Dataverse log
  (file 6812548, near line 1360) decodes a grouping variable that has 631 missing rows in a 1,726-row dataset and then
  tabulates the result. The table holds the eight labelled texts and totals 1,095. 1,095 + 631 = 1,726, and no `.` row
  appears, so the missing rows decoded to the empty string that the tabulation leaves out. A second decode of
  the same shape gives 1,070 + 656 = 1,726. A third log (file 9270317, line 86) lower-cases a decoded variable and
  prints `(1 missing value generated)`.
- **Variable label.** `new` carries `v`'s variable label. Witness: the same tabulations head their tables with the
  source variable's label, not with the new name.
- **Storage type.** `str#`, where `#` is the byte length of the longest label text that a row uses (at least 1).
  Unused labels in the set do not widen it. **No open log runs `describe` or `codebook` after a decode, so no open
  row prints this type.** The rule stays because the engine sizes every other new string variable the same way
  (`generate`, `import delimited`). A later string `generate` from the decoded text sizes itself from its own
  values, so the open rows that follow a decode do not depend on this rule.
- **Format.** The engine's default for `str#` (`%#s`). Not witnessed.
- **Abbreviation.** `v` resolves like other data commands: a unique abbreviation under `set varabbrev on`, and the
  usual error 111 under `off`. `new` follows the name rule `encode` applies (error 198 for an invalid name).

## What refuses at its line

Each refusal names the form (`ose: not implemented: ...`):

- `v` is a string variable;
- `v` has no value label attached, or the attached name is not a defined label set;
- a non-missing value of `v` has no label in the set, including a non-integer value. A label set with a gap
  therefore refuses when a row holds the gap value; no open log shows what the command does then;
- a missing row when the label set labels missing codes (`.a` and so on, as a `.dta` file can store them);
- `maxlength()` or any option other than `generate()`, or `generate` without a name;
- `if`, `in`, a weight, or a `by` prefix (no open log shows these forms);
- more or fewer than one variable;
- `new` already exists;
- label text longer than 2,045 bytes (that would need `strL`).

## Evidence in the open set

The one open package that decodes encodes a string variable and decodes the codes back. Then it lower-cases and
trims the decoded variable. The authors' log prints `(0 real changes made)` for that `replace`, and the engine
matches it. So the decoded text equals the original strings, and those strings were already lower-case and trimmed.
