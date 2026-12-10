# duplicates

**Status (2026-11-26):** implemented in `engine/ose/commands/duplicates.py`; tests in
`tests/unit/test_duplicates.py`. The supported forms use layouts from open logs.

## What is built

| Form | Result |
|---|---|
| `duplicates report varlist` (full variable names) | prints a frequency table; keeps the data and row order and sets `r(N)` and `r(unique_value)` |
| `duplicates drop varlist, force` (full variable names) | keeps the **first** row of each distinct combination, in the current row order; prints the block below |
| `duplicates drop` (no varlist, no option), no row is a duplicate | prints the zero block below; data unchanged |

Equality is exact value equality, column by column. Numeric: `.` and each of `.a` to `.z` are values and equal only to
themselves; `-0` equals `0`. String: byte equality, `""` is a value like any other.

Block for the varlist form (one string variable in the log; several names are joined by single spaces, which 61 multi-variable
echoes in 27 census logs show and none contradicts, counted 2026-11-26 without reading their output):

```
. duplicates drop VARLIST, force

Duplicates in terms of VARLIST

(N observations deleted)
```

The count has a thousands comma and the plural `observations`. Block for no varlist (one package, 51 echoes, always zero):

```
Duplicates in terms of all variables

(0 observations are duplicates)
```

A report groups rows by the selected values. For each group size, it prints the total rows in those groups and
the total beyond one row per group. The results hold the row count and the number of distinct groups.
The lowercase layout comes from the public G1UYL0 build and evaluation logs (Dataverse files 4641908 and
4641927, first table on lines 91–99 and 99–107). The test compares the numeric rows with Python's
`collections.Counter` on invented mixed-key data. See the [command reference](https://www.stata.com/manuals/dduplicates.pdf)
for the semantics and returned scalars.

## What refuses at its line

`force` missing with a varlist; `force` with no varlist; any other option; `if`, `in`, a weight; an abbreviated,
wildcard (`k*`), `_all` or repeated variable name; a no-varlist call where rows would be deleted; `tag`,
`list`, `examples`; a varlist call that would print `(0 observations are duplicates)` or `(1 observation deleted)`
(no open log shows either under a varlist); a heading longer than the line; no observations. A name that matches no
variable is Stata's own error 111. A drop on data whose row order is not settled (for example after an earlier drop) refuses when a dropped row differs from its kept row in another variable, because the kept row is the first in the current order. Under `quietly` the drop is made for any count. A report requires an
explicit varlist and refuses options, qualifiers and a table wider than the configured line. A quiet
report still sets the two returned scalars.

## Evidence

- The varlist block and the count: `03_robustness_clean` of one package, line 180, byte for byte, replayed on the
  shipped `Original data/Original_R8.dta` by the same do-file lines (`decode` replaced by `gen country1 = COUNTRY`,
  which the string variable makes identical; `set rmsg on` dropped): 62 distinct combinations of 7,594 rows, 7,532 deleted.
- The no-varlist zero block: three logs of another package, 17 echoes each.
- Kept rows: compared with pandas `drop_duplicates(subset=key, keep="first")` on 60 invented tables (numeric with
  `.` and `.a`, `-0`, strings with `""` and blanks, one to three key variables): 0 differences.

## Which row is kept, and the order afterwards

**Not settled by any open log.** The manual documents that the first occurrence of each group is kept, and the
replay uses that. The log that witnesses the block is followed by a row-numbering `gen` with `_n`, but nothing printed afterwards
depends on the order: the next steps go through `matchit` (a user-written package the engine cannot run) and keyed
merges. So the row order after the drop (original order, or sorted by the varlist) has no witness.

The engine therefore marks the dataset (`Dataset.order_unsettled`) after every `duplicates drop` it runs, including
the zero case, and refuses on read:

| Refuses while marked | |
|---|---|
| `_n` (also inside `by`), a variable subscript `x[...]`, the running sum `sum()` | |
| an `in` range | |
| `export excel`, `describe` (its `Sorted by:` line), visible `list` | |
| `merge, sorted` | checking the input sort order reads the marked order |
| `merge m:m` | unsupported |
| `collapse` with `first`, `last`, `firstnm`, `lastnm`; `egen tag()` | order within a group |
| `by varlist:` without `sort` when the rows are not in order | Stata may or may not have sorted them |

Order-independent commands still run, including `summarize`, estimation, `keep if`, `drop if`, order-independent
`gen` and `egen` expressions, and `collapse` with sums, means and counts. A `sort` on unique keys settles the order.
Equal keys leave the order inside them open.

`save` writes a regular DTA file. The case run remembers the order mark for that file version, so `use`, keyed
`merge`, `mmerge`, and `append` recover it even in a later do-file of the same run. A separate run starts with
its own file tracking. `clear` and `restore` can change the dataset in memory while the mark on a previously
saved file is still available.

`append` and `mmerge` carry the mark from any input. Keyed `merge` carries the mark through ties in the
result and settles the order when the output keys are unique. `reshape long` emits rows in unique `(i, j)`
order and `reshape wide` emits rows in unique `i` order, so both settle the result.

To lift the guard, a log needs output that depends on the order after a drop (for instance a `list` or a `_n`-based
count after `duplicates drop`): then the order is known and the mark can be dropped for the form the log shows.
