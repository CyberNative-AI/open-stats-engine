# xi: indicator variables for one estimator call

`xi: est depvar x1 i.f x2 ...` writes one indicator variable per level of `f` (the lowest level is left out), prints a
one-line map for each `i.` term, and runs `est` on the varlist with `i.f` replaced by those indicators. The engine
builds exactly the shapes two open logs print and refuses every other, by name (`Unsupported`, command `xi`):

| Form | Witness | Built |
| --- | --- | --- |
| `xi: logit depvar ... i.v ...` | 8K9BBR (substitute-21, syntax.do l.18) | one numeric term, single-digit contiguous levels, no missing values, name of at most 9 characters, no `if`/`in`/weights |
| `xi: reg ...`, `xi: regress ...`, `xi: areg ...` | 4YXPHO (CC0 1.0; log 3178525, do-file 3178576, data 3178523 and 3178522) | the rules below |

The `logit` path is the code that shipped with 8K9BBR and is unchanged; its refusals are listed in
`tests/unit/test_xi_prefix.py`. Everything below is the `reg`/`areg` path.

## What 4YXPHO's log shows

The log has 48 `xi:` blocks: 24 `areg` and 16 `reg` with two `i.` terms, 6 `reg` with one, and 2 `areg` with none. They print
86 map lines in five shapes. Line numbers are the log's.

| Shape | Map lines | First line | Printed |
| --- | ---: | ---: | --- |
| numeric term, 13-character name, levels 3 to 26 | 22 | 38 | name whole; range `3-26`; `(naturally coded; <first indicator> omitted)` |
| numeric term, 14-character name, levels 2000 to 2012 | 16 | 39 | name shortened; range `2000-2012` |
| numeric term typed as an abbreviation, 11-character name, levels 2000 to 2013 | 24 | 347 | the full name; range `2000-2013` |
| string term, 5-character name, 7 levels | 8 | 346 | `(<first indicator> for <name>==<text> omitted)`; range `1-7` |
| string term, 14-character name, 25 levels | 16 | 421 | name shortened, and shortened again inside the parentheses; range `1-25` |

### Rules

1. **Indicator names.** `_I`, the first 9 characters of the variable's name, `_`, then the level (witness: l.38, 39, 346,
   347, 421; the 13- and 14-character names are cut at 9, the 5- and 11-character ones cut only if longer than 9). A
   numeric term uses its own value as the level, so a gap in the values leaves a gap in the indicator names. A string
   term numbers its distinct non-empty texts 1, 2, 3 ... in sorted order (l.346: `1-7`; l.421: `1-25`; the omitted
   text is the first in that order).
2. **The omitted level** is the lowest: the first number for a numeric term, the first text for a string term.
3. **Gapped levels.** The first numeric shape has 17 distinct values between 3 and 26; the map prints the lowest and
   highest value only (`3-26`, l.38), and the indicator for a value inside the range exists (l.40 and l.72 name one that
   has no rows in that block's sample).
4. **Digit widths.** Numeric levels of one digit and two (`3-26`) and four (`2000-2012`, `2000-2013`) are printed;
   string numbering of one digit (`1-7`) and two (`1-25`). The second field of the map line is 20 characters wide and
   is not cut: a 21-character range runs straight into the parenthesis (l.39: no space before `(naturally`).
5. **The term as printed.** The map line starts with `i.` and the variable's name, left-justified in 18 columns. A name
   that fits in 13 characters prints whole (13 characters: l.38; 11: l.347; 5: l.346); a 14-character name prints its first 11
   characters, `~`, and its last character (l.39, l.421). Names of 15 or more characters are not witnessed.
6. **The name inside the parentheses (string terms).** A 5-character name prints whole (l.346); a 14-character name prints
   its first 3 characters, `~`, and its last character (l.421). Other name lengths are not witnessed, nor how this
   width depends on the length of the omitted text (witnessed: 5 and 7 characters), so a string term with any other
   name length, or an omitted text that is not 1 to 7 letters, digits, underscores or dots, is refused.
7. **An abbreviation resolves.** `i.<prefix>` of a name that is unique by that prefix builds the indicators of the
   variable it names, and the map line and stub use the full name (typed 10 characters, resolved 11: echo of l.341, map l.347).
8. **Order.** Map lines come in the order the terms appear in the varlist (l.234 types the two terms in the opposite order
   to l.35; the map lines, l.235 and l.236, follow it). The indicators take the place of their term in the varlist.
9. **Missing values.** Rows with a missing value of the term have a missing indicator (2 rows and 568 rows in the two
   numeric terms; 199 rows with an empty text in the string term, in the project-level data 3178522), so the estimator's sample drops them. The
   observation counts of the plain `reg` blocks (l.234) equal the engine's.
10. **`if` selects the estimator's sample only.** The indicators are written from every row: level 24 of the first
    numeric shape has 53 rows in the data and none in the sample of l.35's `if`, yet the log names its indicator
    (l.40, l.72: `omitted because of collinearity`, `0  (omitted)`) and the map range still reaches 26.
11. **No term at all.** Two `areg` blocks with no `i.` term (l.2143, l.2175) print nothing from `xi`: the command runs as written.
12. **Repeated calls.** The same terms are used again and again in one session, and from the same data (l.35, 94, 155: three
    consecutive blocks with the same two terms). A later `xi:` call must therefore replace the indicators of the earlier
    call. The engine removes the indicators the previous `xi:` call wrote (it remembers their names; `_I*` variables it did not
    write refuse). Only the replacement of an indicator of the same name is witnessed; removing the indicators of a
    term the later call does not use is the engine's choice (see "Not witnessed").
13. **Estimator, options.** What follows the varlist (`if`, `, robust cluster(c) absorb(v)`) goes to the estimator
    unchanged. Its own rules (`regress.md`, `areg.md`) decide what prints.

## Refused (by name, each with a test in `tests/unit/test_xi_linear.py`)

other estimators (`logistic`, `probit`, ...); the standalone form without a colon; three or more `i.` terms; two terms
whose indicator stems are the same; `I.`, `ib#.`, interactions (`i.a*i.b`, `i.a*x`, `a#b`); a variable list that
names an `_I...` variable or has a wildcard or range; weights and `in`; names of more than 14 characters; numeric
levels that are not whole numbers from 1 to 9999, or fewer than two levels; string terms with fewer than two or more than 99
texts, non-ASCII texts or a double quote in a text, any name length but 5 and 14, an omitted text outside the form of
rule 6; an `omit` characteristic on the variable; `_I...` variables in the data that no `xi:` call wrote; a map line wider
than the session's line.

## Not witnessed, so decided by the engine and listed for a ruling

- Removing the earlier call's indicators that the later call does not recreate (rule 12). The tables of the log cannot
  tell this from keeping them.
- The variable label `xi` writes on each indicator: no log prints it. Reading it refuses (`UnwitnessedLabel`), as on the `logit` path.
- Whether a numeric term with a value of 0 or a negative value, or a value above 9999, names its indicator the same way.
- Three-digit levels fall between the witnessed one-, two- and four-digit widths; they are allowed.

## What is left after the prefix runs (4YXPHO, whole do-file)

See `areg.md` ("4YXPHO: what its 26 blocks show") for the `areg` items and `regress.md` for the layout of a plain `reg`.
The whole do-file now builds its first four estimations (an all-zero indicator under `cluster()` is omitted, and
collinear indicators are resolved by the greedy order; `regress.md`, the two sections on `cluster()`) and stops at the
first `esttab` (log l.223, option `f`). Stepped past each refusal, 9 of the 13 clustered blocks with collinear indicators
equal the log below the header layout and 4 differ in one tied pair (`regress.md`).
