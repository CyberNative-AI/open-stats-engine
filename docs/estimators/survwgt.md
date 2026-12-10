# survwgt rake and mmerge: raking weights over one margin

Engine: `engine/ose/commands/survwgt.py` and `engine/ose/commands/mmerge.py`. Tests: `tests/unit/test_survwgt.py`,
`tests/unit/test_mmerge.py`. Real-data case: `tests/cases/open/dv-AZEOHU-DataGenerationAndResults.json`
(authors' log 2753813, linesize 120): two experiments, each with two `mmerge` calls and two raking calls (`survwgt`, subcommand `rake`), then
`regress … [pweight=…], robust` (see `regress.md`). Both commands are community add-ons; they were built from that log
alone, without reading their source or manuals.

## What is built (2026-11-26)

`survwgt rake BASEWT, by(v) totvars(t) generate(new)` with exactly one `by()` variable and one `totvars()` variable.
It prints nothing and creates `new` as a double. Refused with Unsupported: any other subcommand, a second `by()` or
`totvars()` variable, any other option, `if`, `in`, weights, a category whose rows do not share one total (or where the
total is missing), and a category whose base weights sum to zero.

`mmerge key using FILE.dta` with one numeric key, the using file keyed (no repeated or missing key), and a master that
does not identify observations by that key. Refused: any option, a second key, a string key, a using name without
`.dta`, a master key value that has no row in the using file, a master that is unique on the key, shared variables of
different storage types. Each refusal comes before the data change and before any output.

## Algorithm and sources

Raking (iterative proportional fitting) scales the weights until the weighted counts of every category of every margin
equal that margin's population totals: a pass over margin m multiplies the weights of category c by T_mc / Σ_{i∈c} wᵢ,
and passes repeat over the margins until the weights stop changing (Deming and Stephan 1940, *Annals of Mathematical
Statistics* 11:427; Kalton and Flores-Cervantes 2003, *Journal of Official Statistics* 19:81).

With **one** margin the first pass already satisfies the margin, and a second pass multiplies every weight by 1. So
raking over one margin is post-stratification in a single step:

    new_i = base_i · T_c / Σ_{j in c} base_j      (c the category of row i)

`test_one_margin_is_post_stratification_and_one_ipf_pass` checks this against an independent loop written in the test
file: one pass equals the closed form, and two passes equal one. The stopping rule (tolerance, maximum passes, the
measure of change) matters only with two or more margins. The open logs show none, so more than one `by()` variable
raises Unsupported instead of a guess.

Missing values: a row whose category (the `by` variable) or base weight is missing gets a missing new weight. The
log is consistent with this and does not prove it alone: with this rule the printed `(sum of wgt is …)` of all four
weighted models (and their N) match the log; the rows with a missing category are the only ones it affects.

The total for a category is read from `totvars()`, which holds the same number on every row of the category (it comes
from the using file of the `mmerge`). A category that only exists in the using file (a using-only row) is a group of
one row: its weight is its total.

## mmerge: what the log shows

The table has the fixed layout in the module docstring of `mmerge.py`. Facts taken from the four calls:

- Rows stay in master order; using-only rows follow. Row order is not witnessed in the log (the later models do not
  depend on it to the printed digits); the result is marked unsorted.
- A master row with a missing key is kept, gets code −1 (`matchvar==missing in master data`) and missing values for the
  using variables. A matched row is code 3. A using-only row is added, with the using values and missing master values,
  code 2.
- For a variable present in both files, the master's value is kept (the line `common vars` lists them). Using-only rows
  take the using value.
- The key keeps the master's storage type (its storage type differs between the two files).
- `_merge` is created; a `_merge` left by an earlier `mmerge` is replaced, and the master's variable count in the next
  table does not include it.
- "vars" in the result line equals the variables now in memory (with `_merge`) plus one. In the four calls this reads
  as the key counted twice. It is the same number either way.
- Codes without a witnessed text (1, master only, and the update codes) are not printed: a master key with no using row
  raises Unsupported.

## Checks and differences

- Four weighted `regress` blocks of the case (two weights in experiment one, two in experiment two) match the author
  log in every digit: Σw, N, F, R², Root MSE and all 12 coefficient rows each (checked with a scratch replay that
  skips the commands that stop the case later). Storing the new weight as float instead of double changes two
  cells (a standard error and an interval end) in the last digit, so the weight is a double.
- In the open harness the case now passes both Merge Weights blocks up to the first `esttab` that needs several stored
  models. Differences from the log that remain in the block: the variable counts in the `mmerge` table (the engine's
  data has 14 fewer variables at that point: the case's `insheet` already gives 40 variables where the log has 51,
  and 3 more of the 14 are not traced), and the newer layout of the regress header and column titles.

## Still open

Two or more `by()` variables (convergence rule), `if`/`in`, other `survwgt` subcommands and options, `mmerge` with
options (`unmatched()`, `update`, `uif`, `ukeep`, `type`), string keys and multiple keys.
