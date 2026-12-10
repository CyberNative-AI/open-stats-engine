# Architecture decision record

Decided 2026-11-24. Revisit triggers are
listed with each choice. Later changes are added as dated entries at the end.

## 1. Implementation language: Python 3 with NumPy and SciPy

The engine is a Python package (`engine/ose`, working name). Python runs the
interpreter, the commands and the output layer. NumPy holds the data and
SciPy supplies special functions and distributions.

Why: the work is thousands of small commands checked against real logs, so
the speed of writing a correct command matters more than raw speed at the
start. NumPy's float32 type gives exact `float` storage rounding (a common
source of wrong digits). LAPACK through NumPy is a well-tested numeric base.
Python also runs in the browser through Pyodide with NumPy and SciPy included,
so one code base serves the laptop, CI and the browser.

Rejected:
- **Rust compiled to native and WebAssembly.** Fastest, and the best browser
  story, but three to five times slower to write per command, no linear
  algebra library as mature as LAPACK in the browser, and no Rust toolchain on
  the host today. Kept as the plan for hot kernels (see trigger).
- **TypeScript.** Runs in every browser with no runtime download, but no
  dependable linear algebra or distribution library, and float32 handling is awkward.
- **R or Julia as host.** Mature statistics, but R's own semantics leak into
  results, the browser builds (webR, Julia WASM) are heavier or immature, and
  both narrow the contributor pool.
- **C or C++.** Fast and portable to WASM via Emscripten, but slow to write
  and easy to get memory errors in, with no gain over Rust.

Revisit when a corpus case takes more than ten times its author's reported
runtime, or the browser page cannot load in under 15 s on a normal laptop.
Then move the hot kernel (sorting, group operations, fixed-effect absorption)
to Rust exposed to Python, not the interpreter.

## 2. Data layer

One in-memory dataset of typed columns. Numeric columns are float64 arrays
using the `.dta` double encoding of missing values: system missing is 2^1023
and `.a`–`.z` follow it. These values are finite and larger than any valid
number, so comparisons order missing values exactly as the language does
without special cases. Each column keeps its storage type (byte, int, long,
float, double, strN, strL); assigning to a `float` column rounds through
float32. When `replace` puts fractions into a `byte` or `int` column, the
column becomes `float` (double only if float rounding would change a whole
number in the same replacement). Counted on 2026-12-03 across the census logs:
`was byte now float` 182 lines in 24 logs and `was byte now double` none;
`was int now float` 76 lines in 37 logs. The only `was int now double` lines
(60, in one log) come from `merge` key promotion, not from `replace`. Strings are object arrays. Value labels, variable labels, formats,
characteristics and the sort order travel with the dataset. The `.dta` reader
covers formats 113–115 and 117–119 and the writer produces format 118. Both
are written from the published file layout.

Rejected: pandas (its own missing and type rules would have to be undone
everywhere), Arrow (good for scale, but no extended missing values and no
float32 rounding rules; may back large data later).

## 3. Numeric core

NumPy/LAPACK for linear algebra, SciPy for distributions. Each estimator
records in `docs/estimators/<name>.md` the algorithm used, its source, the
independent implementation it was compared with (statsmodels, linearmodels,
R's fixest or a closed form), and the largest difference seen. A command
that meets a case it does not handle raises "not implemented". It never
prints a number it is not sure of.

## 4. Language front end

Hand-written, in two phases, as the language itself works:
1. `lexer.py` turns do-file text into logical lines (comments, `///`
   continuation, `#delimit ;`) and keeps the physical lines for the log echo.
2. At execution time `macro.py` expands locals, globals, `=exp` and extended
   functions. The interpreter then reads prefixes (`capture`, `quietly`,
   `by`) and dispatches the command, which parses its own arguments with the
   shared splitter (`syntax.py`: varlist, `if`, `in`, weights, `using`,
   options with minimum abbreviations). Expressions use a Pratt parser
   (`expr.py`) whose trees are cached and evaluated as whole-column NumPy
   operations. `by` groups supply `_n`, `_N`, subscripts and running sums.

Rejected: a parser generator (ANTLR, Lark). Macro expansion changes the token
stream at run time and every command has its own syntax, so a single grammar
does not fit and would have to be bypassed constantly.

## 5. Output and matching

Output is produced by our own formatter: display formats (`%9.0g`, `%9.2f`,
`%12.0fc` and others) and per-command layouts. Layouts are learned from
published logs and pinned by tests taken from corpus cases, never from the
vendor's text. The harness compares the engine's log with the author's log
under `docs/matching-rules.md`: unwrapped, block by block, token by token,
numbers within one unit of the last digit shown.

**Results tables (`esttab`).** `esttab` belongs to a community
package, not to the vendor; its layout is learned from the authors' CSV files
(HNPXO1, 12 files) and the log line `(output written to FILE)`, and compared
byte for byte by `harness/csvcompare.py`. One call shape is built: `esttab
<stored reghdfe estimates> using FILE.csv, replace mtitle() se b(%12.4f)
star(* 0.1 ** 0.05 *** 0.01) s(N r2_a, fmt(%9.0f %9.4f %9.4f)) compress
nogaps`. Any other option, option value, target type, missing estimate or
estimator raises `Unsupported`. Details and the rules read from the files:
`docs/estimators/esttab.md`.

The comparator exits 0 only when at least one table was compared and all were
identical; 1 on any difference; 3 (`INCOMPLETE`) when no table was compared, with
a one-line reason such as the run folder passed instead of its `work` subfolder;
2 on a malformed invocation (2026-12-04). Exit 3 here is the
comparator's own code, not the engine's internal-crash code in `docs/io-contract.md`.

## 6. Browser build

The same package runs in Pyodide inside a Web Worker. The page loads Pyodide
with NumPy and SciPy, installs the engine wheel, mounts the user's do-file and
data in the in-browser file system, runs it and shows the log. Nothing is
uploaded. The engine exposes one function
`run(dofile_text, files) -> log_text` (`engine/ose/web.py`; `run_with_svg`
also returns SVG exports and the exit code).

Measured 2026-11-24 (`web/MEASUREMENTS.md`): **go.**
First load 30.2 MiB (SciPy's wheel is 16.4 MiB of it); cold start to ready
5.5 s median in Chrome, 7.2 s in Firefox, loopback, desktop; warm run of the
100-observation example 7-11 ms; peak memory 0.6 GB Chrome, 1.5 GB Firefox.
Under the 15 s revisit trigger on a laptop with ordinary broadband; at 10 Mbit/s
the download alone is about 25 s. Not measured: phones, a real network.
Pyodide 0.29.4 ships SciPy 1.14.1 and NumPy 2.2.5, older than the native
build; the conformance suite runs natively, so a browser-only numeric
difference would go unseen until the harness also runs under Pyodide.
The public page never serves an author's data file, and its public build
contains none. The local workspace (`web/serve.py`) differs on purpose: on
loopback only, and only when the user opts in (`web/build.py
--with-replication-data`, then `web/serve.py --with-replication-data`), it
fetches the authors' replication dataset from its archive to the user's own
machine and serves it to the user's own browser, for personal replication
under the authors' terms. No public build contains that dataset or that route.

## 7. Corpus and scoring

Cases are JSON pointers (archive, DOI, file IDs, licence, hashes) in
`tests/cases/<set>/`. Files are fetched at test time into a local cache
(`$OSE_CACHE`, default `~/.cache/open-stats-engine`), never stored in git.
`harness/run.py` writes the score file; dated scores are published separately.

## 8. Package installs and bare `log` (2026-11-25)

The engine has no installer: it supplies the commands it implements and stops
with `Unsupported` at any other. `capture ssc install X` and `capture net
install X`, with output suppressed (not under `noisily`), are a no-op that
leaves `_rc` 0: an author's run prints nothing there either, no data changes,
and every command from a package the engine lacks still stops loudly where it
is used. Assuming the install succeeded follows the authors' own run, which had
the package. A shown install is also a no-op while no log is open and the running do-file
opens its own log at a later line (amended 2026-11-26): the
installer's messages went to the authors' screen before their log existed, so
the published log cannot hold them (UYWSDC: five `ssc install` lines, then
`log using`). **Amended 2026-12-08: every `ssc install` and `net install` is a no-op
that prints nothing**, shown or not, log open or not. What a shown install prints is
the state of the authors' ado folder, not a result: across the census logs, 171
shown installs in 71 logs print `checking PKG consistency and verifying not already
installed...` and then `all files already exist and are up to date.` or
`installation complete.` (169), or an `r(602)` refusal to overwrite (2). Stopping
there withheld every result after it (J0ALHI: four shown installs at lines 16-28
stopped all 429 commands). The engine's row for a shown install now differs from
the authors' (it prints none of those lines) and scores as such; no matching rule
sets installer lines aside. Other `ssc` and `net` subcommands (`describe`, `from`,
`get`, `hot`) stay `Unsupported`.

`set rmsg on` refused from 2026-11-26 to 2026-12-03; since
2026-12-03 it is stored and prints nothing. Stata then prints `r; t=SECONDS H:MM:SS`
after every later command (26 census logs). That line is clock output: matching
rules .29 set it aside on both sides and say the engine prints none, so a user who
turns it on sees no timings (a known omission, not a wrong number). Bare `log` is `log query`, which the engine already
runs without output (the status display is not printed; a known omission, not
a wrong number). Evidence: open packages MOAKFJ (bare `quietly log` before
`insheet`) and ALS5GH (a captured `ssc install` of a table-export package before `import`).

## 9. Merge-check layout follows the newer form (2026-11-25)

`merge` reports print the `Result … Number of obs` heading and `tab _merge`
prints the `Matching result from merge` header, whatever `version` the do-file
declares. Older author logs print an earlier form (`note:` prefix on the storage
promotion, `# of obs.`, lowercase `matched (3)`, a `_merge` header); counts and
percentages are the same in both. Public logs show no version boundary for the
switch: logs with no `version` line print both forms, and logs declaring 14 and
15 each print both, so the executable the author ran, not `version`, selects it.
Only one package anywhere declares 12 or lower (version 11, old form). The four
R7RYIV `tab _merge` blocks therefore stay WRONG on layout as a known difference
from an older executable. Reopen if several packages at 12 or lower show only
the old form. Evidence: a replay of those blocks, and counts by declared
version in the open-side pool and the wider corpus.

Amended 2026-11-27: the width of the `tab _merge` table is not
release-keyed. Counted across the wider corpus (counts only), 55 one-way blocks
in about 30 logs, in both wordings and with every set of codes shown (1/2/3,
1/3, 2/3, 3 alone), print a 23-column stub: the widest of the five outcome
texts. None sizes the stub from the codes shown, as we did before (16 columns
with all three codes; a refusal when code 1 was gone). The engine now prints a
23-column stub for the label table `merge` writes, wrapping the variable label
over two header lines; a user's own label tables keep the shown-versus-defined
refusal. The older wording (lowercase outcome texts, the variable name as the
only header line) is still release-keyed. No program, package, README or
`version` line selects it (a single G1UYL0 run prints three merge-table forms
under one banner), so we add no derived selector and no merge-only profile. A
replayer who declares the release they ran will get it through the one explicit
`--release N` setting for `summarize` (below), which does not cover `merge`.
G1UYL0's eight such `merge` blocks score WRONG with equal numbers.

Amended 2026-11-27: `ose run --release 13` prints the older plain `summarize`
table. It is off by default, so output without it is byte-identical to before. 13
is the only accepted value; any other value is refused with a nonzero exit before
the run starts, because no open log witnesses another. Under 13 only the plain
`summarize [varlist] [if] [in]` table changes: the `Obs` header cell and the count
field are each one column narrower (counts end under the `s` of `Obs`), the label
reads `Std. Dev.`, the rule after the `+` is 56 dashes instead of 57, and counts
print without thousands separators. A count of ten or more digits, which would
touch the bar, refuses. Every other `summarize` display (`detail`,
weights, `separator()`, `format`, a `by` prefix) refuses under 13; a run
that prints nothing (`quietly`, `meanonly`) is unaffected. Every other command
keeps its current output. The replay harness reads the release from the expected
log's banner, the way it reads the line width: exactly one banner line in the
first 20 lines, naming release 13. No banner, a second banner, or another release
passes nothing. The engine never infers the release from the do-file.
Evidence: the five G1UYL0 author logs each carry one start-up banner naming release
13 and print all 14 plain tables in this one layout (269 rows, every count
field 10 wide; tables up to 77 rows, ruled after every fifth; counts of 2,729 and
2,753 print as 2729 and 2753; the rule is 13 dashes, `+`, 56 dashes). The numbers
in these tables equal the engine's. Of 2,091 census logs, only these five carry a
13.0 banner, so no other replayed log changes. Not covered, and not built: the
`detail` layout (these logs print `Sum of Wgt.` and counts without separators
there too), and release-keyed forms of any other command.

## 10. Imported decimals take the session's default type (2026-11-25)

`import delimited` and `insheet` store a column with any non-integer value as
the session's default numeric type: `float` (rounded) unless `set type double`
is in effect, in which case `double`. This is the rule `generate` already uses.
Integer columns keep the narrowest exact type; integers beyond `long` keep the
earlier exact-`float`-else-`double` rule, which no published log witnesses yet.
Decimals beyond the `float` range refuse under the default type.

Evidence: PXAPMY (log 10539699, CSV 10539698) prints the final `zinb` log
pseudolikelihood to 5 decimals. We fitted each storage choice with an
independent NB2-plus-logit implementation (SciPy, not the engine). Each
reference fit stopped at a local maximum: max |gradient| <= 2e-7 and a
negative-definite Hessian. Under the previous rule (decimals `double`, `gen`
`float`), the reference fit's log likelihood rounds below the printed value in
model 1 (short by 9.6e-7) and model 12 (short by 1.9e-7). With decimals as
`float`, the reference fits print the authors' digits in all 11 blocks they
cover. With everything `double`, the reference fits also do; this is why
`set type double` stays available. This is numerical evidence from local
maxima, not a bound: we have no global upper bound for the zero-inflated
likelihood, so a fit we did not find could in principle reach the printed
values under the previous rule. MOAKFJ and ALS5GH cannot discriminate
(decimals arrive through `destring`, or none exist). Limits: one reference
implementation; model 12's margin needs it accurate to 1e-7. Reopen if a
second independent fit moves either value across its interval, or a
published log shows imported decimals with digits `float` cannot hold.

Precision: `set type double` stores the nearest binary64 value, which holds
15 to 17 significant decimal digits, not every digit a long decimal writes.
The reader checks integer tokens against the type that stores them. `float`
holds every integer up to 2^24 (16,777,216) and `double` up to 2^53
(9,007,199,254,740,992). An integer token that writes a digit its stored value
loses refuses in any notation: `9007199254740993` and `9.007199254740993e15`
in any column, and `16777217` in a `float` column with decimals. A token such
as `3.5e38`, whose written digits a `double` keeps, reads. `float` is chosen
only inside its range (magnitude up to about 1.70141173e38); larger `float`
encodings are missing values in a `.dta` file, so such integers stay `double`.

## 11. Factor base level: lowest in the sample; one level is refused (2026-11-25)

`i.v` without `ib#.` takes the lowest level in the estimation sample as its
base, also when the data holds a lower level that the sample lacks. Witnessed
for `regress`: R7RYIV fits `i.regno` after a `merge` that leaves using-only
rows, the data's lowest `regno` is absent from the 918-row sample, and the
authors' log matches with the sample's lowest level as base. That rule is
applied to every command that expands factor variables (`reghdfe`, `logit`,
`margins`) as an inference: Stata builds the base in its shared expansion, not
per command; no log tests it for the others.

A sample with one level of a non-lone-slope `i.v` is refused in `fvars`, naming
the variable. Witnessed: the authors' `logit` logs print `note: <level>.v
omitted because of collinearity` for the sole level, whichever it is, and the
engine would drop the factor without the note. Lone-slope components
(`i.v#c.x` only) show every level and read no base, so they are exempt.
Reopen if a log shows another base for a sample without the data's lowest
level.

### 11.1. `ivregress` reads factor levels from the dataset (2026-11-27)

The open UYWSDC replication supplies a command-specific exception. The two
robust 2SLS fits select 813 complete rows. See [the estimator note](estimators/ivregress.md)
for the do-file, dataset and log pointers. The selected years form an interior
range of the dataset's years, and the sample leaves one non-base region empty.
The log marks out-of-sample levels as empty and omits the last populated year
as collinear. The lowest region stays the hidden base. This differs from the
sample-lowest base witnessed for `regress` in R7RYIV. The existing
`reghdfe`, `logit` and `margins` inference still stands for each command and
is now known to be command-specific.

For included `i.v` terms in `ivregress`, the default base is the lowest
nonmissing level in the data in memory. The output marks levels absent from
the sample as empty. When the base is empty, the populated indicators sum to
the intercept, so omit the highest populated level. Notes follow the varlist
and level order. Empty and omitted rows enter neither the fit nor the
instrument list. The engine refuses two empty factor bases, one populated
level, and any residual rank deficiency in the structural or instrument
matrix. See the [estimator note](estimators/ivregress.md) for scope and sources.

## 12. Suppressed displays still validate their arguments (2026-11-25)

A display-only command can skip layout when output is suppressed. It still
parses the command, checks its options, resolves variable names, and validates
`if` and `in` qualifiers. The suppressed `list` and legacy `table, contents()`
paths emit nothing and leave `r()` and `e()` intact. Their visible layouts are
unsupported.

The open AZEOHU replication calls the helpers with `run`. Each helper lists
the data it just entered and asks for a table of sums. The author log contains
no output from those commands. The visible frequency tables in the calling
script still use the legacy frequency layout.

## 13. `estimates clear` drops stored names; old results refuse until replaced (2026-11-26)

The open logs show the bare form 29 times in five packages (AZEOHU, YL87YD,
K60W5D, LJXGBB, 5T2U2K). It prints nothing. In every case the next read of
results follows a new fit or a command that sets `r()`. No log shows whether the
previous `e()` or `r()` can still be read after the clear. So the engine removes
every stored name, and any read of the previous `e()` or `r()` refuses
(Unsupported, exit 2) until a later command replaces them. The cost is a refusal
where a do-file reads old results; the engine never prints a guessed value.
Named forms, options and the two-letter abbreviation refuse. Reopen when an open
log reads either result between a clear and the next fit.

## 14. Author-shipped programs and Mata (2026-11-26)

When a do-file defines a program (`program define`, or a `run`/`do` of a shipped
`.ado`), the engine executes the definition only through its own interpreter.
The authors' code is the specification of that run. The engine never replaces it
with something it guesses is equivalent. Three consequences:

1. **A definition whose name the engine already implements refuses at the
   definition** (Unsupported, exit 2). Seven census packages ship their own
   spatial-HAC helper, and the file hashes all differ. If the engine ran its own
   estimator in place of the authors' file, it would pick code by name match.
   A different version of the helper (another kernel or cutoff rule) would then
   print a plausible wrong number. A later, explicit user option may let a
   person choose the engine's command for a named program. It applies to that
   run only, never by default, and scored runs never set it.
2. **Mata refuses** wherever it is reached: a `mata` block, `mata:` lines, or a
   shipped `.ado` that is mostly Mata. Census reach (count only, 3,332 Dataverse
   log files): `mata` echoed in 41 files, an author `program` definition in 113,
   `syntax` inside a logged program in 12, and a `run`/`do` of an `.ado` in 8.
   That is too small to justify a Mata interpreter now. Reopen when Mata is the
   first stop of at least 5% of open cases, or one of the three largest stops in
   a held-out score.
3. **Programs run in the forms already built** (positional `args`, no `syntax`,
   no nesting, no recursion). Anything else refuses where it is reached.

Effect: G1UYL0's evaluation cases stay stopped at their spatial-HAC helper, which
is mostly Mata, even once the engine runs the installed spatial-HAC command.
H0TT9U, which calls the installed command and ships no helper, is the case that
command serves.

## 15. A do-editor selection run is replayed as the selection (2026-11-26)

Some published logs come from running part of a do-file from the do-file
editor: the log shows `do` of an editor temp file (`SD12345.000000` on macOS,
`STD….tmp` on Windows) and then echoes that begin at a later line of the
authored file. In the census, 88 of 3,439 log files (68 packages) have such a
run. The commands before the selection never ran in the authors' session, so
replaying them tests something the authors did not do. In 3KKGGB those lines
are three `ssc install` calls, which stopped the replay before any scored line.

1. **The case manifest may name `selection_from`**, the first do-file line of
   the selection. The harness replays the authored file from that line to the
   end, byte for byte. It does nothing else: no lines are added, edited or
   reordered, and the field holds a line number, never author text.
2. **The cut must fall between statements.** The harness refuses a manifest
   whose line follows a `///` line, sits inside an open `/* */` comment, or
   follows any `#delimit`. A refusal leaves the case on its whole file.
3. **The line comes from the case's own log, set when the case is built**, the
   same way a `path_maps` entry is: on the open set by the builder who reads the
   open log, on the held-out set by the held-out scorer before the run. The engine
   never reads an expected log.
4. **The denominator does not change.** Scored commands are still the log's
   echoes (rules section 1); a selection only stops the replay from running
   lines the authors skipped.

Only one open case needs it today: 3KKGGB starts at line 14. The other two open
selection runs (3ZVRIQ, PXAPMY) begin at line 1. The field has no end line
yet: a selection that stops before the do-file's last line would replay lines
the authors skipped, so such a case does not get the field until one is built.

## 16. Declare an author directory from a read line (2026-11-26)

A case can use `{"read_line": 12, "local": "data"}` when the author's script
has no `cd` for an input. The harness reads the literal filename from the
numbered do-file line and binds its directory to `data`. The line must be a
single `use` (or `u`), `merge … using`, `joinby … using`, or
`infile … using` statement. The filename can omit its extension. The harness
rejects comments, computed filenames, and destinations outside the workspace.

The CLI treats the author's `~/` as a case-sensitive path prefix of its own.
The longest declared prefix wins. A missing file under that prefix reports
the requested path and the mapped local path. A suggestion for an unmapped
read still requires an explicit binding before the engine can read the file.

## 17. Plain sorts can leave row order unsettled (2026-11-27)

An ordinary `sort`, `gsort`, or `bysort` leaves row order unsettled when
two rows tie on all sort keys and differ in another variable. `bysort g (t)`
sorts on both `g` and `t`. Rows that agree in every variable cannot introduce
an unsettled order. A later plain sort on unique keys settles the order.
`sort, stable` preserves both the incoming order within ties and the incoming
mark. The publisher's documentation says only `stable` keeps tied rows in
their incoming order ([sort](https://www.stata.com/manuals/dsort.pdf)).

**Already sorted is left alone.** When the engine's own record says the data
are sorted by a key list that begins with the new keys (for example `sort g t`
and then `bysort g:`), a plain ascending sort reorders nothing. The incoming
order and its mark stay as they were, as with `stable`. Two sources support
this, and neither is a run of Stata: the publisher's documentation says an
already-sorted dataset sorts at once, and public user reports say that data
already in key order keep their order. Data that happen to be in key order
without that record still count as an ordinary tied sort. Reopen this rule if
a log shows a read of tied rows after such a sort that disagrees with it.

The sort completes. Commands that use the row-order guard refuse when they
read unsettled order. Commands that do not read it can still run.

## 18. Removing files stays inside the run's folder (2026-11-27)

`rm` and `erase` (the publisher documents them as one command) remove one
existing file. The open logs show a do-file removing files it saved itself,
by exact name, after their last read: nothing is printed and the data in
memory do not change (7 echoes in 3 open cases).

A file that is not there is not an error. One open log erases the same
literal name twice in a single run, and every file written between the two
lines has its own name in another folder, so at least one of the two found
nothing to remove. Both print nothing and the run goes on to `log close`. An
uncaptured error would have stopped the do-file, so the return code is 0, and
`capture` leaves `_rc` at 0 as well. The engine adds a one-line note on
stderr naming the file, so a user who mistyped a name still finds out; the
log is unchanged. That run was on Windows; no open log shows another system.

Everything else refuses, and `capture` does not hide the refusal:

- a path outside the folder the run started in or a `--path-map` folder,
  including a link that points outside. The only exception is a name handed
  out by `tempfile` in the same run. An author's absolute path counts as
  inside once `--path-map` binds its folder;
- directories, links, wildcards and options.

Reopen this section when an open log shows `rm` or `erase` of a missing file
followed by an error line or `r()`, or a directory or wildcard form with what
followed. (Amended 2026-11-27, same day: the missing-file refusal was dropped
on the witness above.)

## 19. outreg stores rendered table snapshots (2026-11-27)

A stored one-column `outreg` table is an immutable set of formatted rows,
a heading and a note. Replay and append use those cells directly. The
regression and its p-value are needed only when a coefficient is first
formatted. A later fit or a changed star cutoff must have no effect on
stored cells. A store may replace an existing name without changing any table
that already appended its rows.

The open appendix evidence is identified in
[outreg](estimators/outreg.md). Revisit the table representation when an
open source requires numeric transformations on stored tables or a layout
that needs more than one value column.

2026-11-27. The engine stores the printed line width (default 79). `--linesize` takes the header rule plus one, `set linesize` takes the printed width, and `c(linesize)` reports the printed width.

2026-11-27. `describe` uses the newest witnessed header at every width where its grid fits. The release markers paired with 201 old and 11 new headers without a crossover, and all 77 measured grids placed their headings at offsets 17, 35 and 46. The rule and label wrapping use the printed width, which the rule matched in 8 of 8 explicit settings and 71 of 72 new-form blocks with a derived width.

## 20. Robust IV diagnostics use separate degrees-of-freedom corrections (2026-11-27)

The first-stage tables use nominal instrument slots for HC0 scaling and
fitted residual degrees of freedom for t and F reference distributions.
The excluded-instrument F uses the instrument rank for both. The
endogeneity regression F uses the augmented rank for both. Shea's
adjustment includes one intercept correction to the nominal count.
The open estimates with both `i.year` and `i.countryid` distinguish the
instrument rank from the augmented rank, and the complete-case
colony sample distinguishes both nominal corrections from fitted rank.

The robust score tests use uncentered moment Grams. They refuse singular
Grams. See [the estimator note](estimators/ivregress.md) for the equations
and the open replay.

2026-12-03. The `regress` header prints Root MSE as an automatic `%7.0g` field without the leading zero: five significant digits from .1 up, five decimals below .1. Of the 63 unweighted open Root MSE values between .01 and .1, 61 print six characters and 2 print five; none prints the seven characters that five significant digits would usually give. No unweighted open value lies below .01, and there the five-decimal rule and a four-significant-digit rule disagree, so the engine refuses below .01.

## 21. tabstat prints the older release's wording (2026-12-03)

Every `tabstat` table prints the lowercase heading `variable` and lowercase
statistic names (`N` stays upper case; the standard error of the mean reads
`se(mean)`). Until today the ungrouped count, minimum, mean and maximum table
printed a newer release's capitalised wording under section 9's
newest-form rule, while the grouped table and every other statistics list
already printed the older wording. Counted across the wider corpus (header
lines only), about 520 tabstat headers print the older wording and about 13
print the newer one, and the newer wording is witnessed for only five
statistics. A newest-form default would refuse most witnessed tables, and a
wording chosen by the statistics list would put two releases into one command.
No program or `version` line selects the release. Logs from a newer release
score their tabstat header lines as WRONG on case, with equal numbers. Reopen
if `--release` gains a value whose open logs print the capitalised tabstat
wording. Evidence: three open witnesses with 2, 3 and 4 columns, the census
count, and an open rescore in which two four-statistic rows move from WRONG to
MATCH and no row is lost.

## 22. `local name : di %W.Df exp` keeps the format's padding (2026-11-28)

The one witnessed use is the QQGCLX Figure 6 label block: `local margin_3f : di
%9.3f r(mean)` after a one-observation `summarize`. The macro receives the
number rounded to D places and right-aligned in W, with the padding kept. The
author log shows the later numeric `di` of that text as `.063` and `.03`, and
the source removes spaces from the standard-error text. The engine keeps
space padding for the local assignment. Global assignments and inline
extended macro expansions still refuse `: di`. The local form refuses a
missing value, a string, more than one item or any directive, a format other
than space-padded `f`, a value wider than the format, and any value that would
print as negative zero. The tie check applies to the evaluated binary64 value
at the requested decimal cut. Native Stata was not run on this form.

## 23. Author paths resolve by one written rule (2026-12-06)

Replication mode, off by default: `ose run --author-paths resolve`. Off keeps
the publisher's behaviour, so a missing path is an error, byte for byte as
before. The open harness passes the flag for every case. Before it, six open
cases carried hand-written `path_maps`, and held-out cases had none, so the two
sets took different routes past the same kind of line. In the census (643
packages, counts only), 597 of the 1,328 logs that read data do it through a
location on the author's own machine.

An author path is one that is absolute after macro expansion: POSIX `/`, a
drive letter, UNC, or `~/` (and a bare `~` for `cd`). The rule applies only when
that path does not exist on this machine. A `~` path never counts as existing
here. A `..` in the path is resolved by name first, as the author's machine
resolves it, and never above the drive, share or `/` the path starts from
(2026-12-07): `E:\project\code\..\logs\main.log` is matched as
`E:\project\logs\main.log`. Before, any `..` left the rule unapplied, so a
drive or UNC path stopped as `cannot resolve foreign path` (r(603)) and a
POSIX one as a missing file. The shape comes from a root global joined with
`..` (`"$root\..\logs\main.log"`); in the census, 3 packages have it in a log
header. The stderr line and the one-file point below use the path as given
and as resolved, respectively, so two spellings of one author file are one
author path. Matching looks below the directory the run started in. It compares
trailing names, longest first. At each length an exact-case match is tried
first, and a casefolded one only when there is none. Directory links are
listed but never entered. An entry that resolves outside the start directory
is never offered.
A path from the root of the author's current drive (one `\`, then names: `\logs\main.log`) is an author path
too (2026-12-07), resolved as the same path with `C:` in front (same local file, same refusal, same return code), never
existing here, and kept apart from `C:\logs\main.log` by the one-file point; a UNC or drive-relative path does not change.

- **R1, `cd`.** If exactly one directory matches, the run changes into it.
  Otherwise it changes into the start directory, which is the edit a
  replicator makes to an author's `cd` line.
- **R2, reads** (`use`, `merge`/`append`/`joinby … using`, `infile`,
  `insheet`, `import delimited`, `do`/`run`, `graph use`). The one matching
  file is read. Two or more matches refuse with r(601) and list each candidate
  on stderr. No match leaves the usual error.
- **R3, writes** (`save`, `export`, `graph export`, `log using`, `esttab
  using`, `postfile` and the other writers). The file's directory is found as
  R2 finds a file. If no directory matches, or more than one does, the write
  refuses with r(603). The engine never creates an author directory.
- **R3 for `log using` (2026-12-07).** When no directory matches, the log is
  written in the start directory under the author's file name, as R1 sends a
  `cd` there. Several matches still refuse. A log copies the transcript, so
  where it lands cannot change a result; `save`, `export` and the other
  writers keep the refusal. A file already there keeps the usual rules: r(602)
  without `replace` or `append`, and the one-file point below for a second
  author path. Reason: in the census (643 packages with a file listing,
  counts only), 1,530 logs name an absolute author log path in their header.
  R3 finds the folder for 455 and none for 1,067 logs in 430 packages; most
  often the author logs into the project root, which is the start directory
  and is never below itself. The flagged held-out run of 2026-12-07 stopped
  on this write in 41 cases (15 packages), its largest remaining `ERROR`
  class. Under the flag the deposit's own log can be overwritten when the
  author wrote `replace`, as already happens when R3 finds its folder; the
  harness reads authors' logs from its cache, not the work copy.
- **One local file, one author path.** Two different author paths name two
  different files on the author's machine. When a read or write under R2 or R3
  reaches a local file that an earlier resolution in the same run reached from
  a different author path, it refuses (r(601) for a read, r(603) for a write)
  and says so on stderr. Paths compare as the author wrote them, with Windows
  letter case ignored. Reason (2026-12-06): in G1UYL0
  evaluation_A1 the authors merge `…/agricultural_land/data` at do l.85 and
  `…/1890/data.dta` at do l.148; the deposit holds only the first. Without
  this point the suffix rule sent both to the one `data.dta`, the l.148 merge
  printed 229 unmatched rows against the authors' 178, and the run stopped at
  a missing 1890 variable. Matching output after that merge is still output
  computed on the wrong file. The guard sees only the second path: whichever
  author file is read first takes the local file, so a run whose first read
  already reaches the wrong file is not caught. The stderr line is the
  replicator's record of every resolution.

`confirm file` and `erase` neither read nor write data, so they keep their
behaviour without the mode. A declared `--path-map` still wins over the rule.
Relative paths do not change, and a relative `cd` to a missing folder stays
r(170).

Each resolution prints one stderr line,
`ose: author path <given> -> <local>`, with `<local>` relative to the start
directory. Nothing goes into the transcript. The run counts as one with a
declared map for matching rules .16, so the scored record says `path_mapped`.

Open effect on main of 2026-12-06: the four mapped `cd` cases and G1UYL0
evaluation_A1 run without their maps, and every open row scores as it did
with them. evaluation_A1 still stops at do l.148, now by the one-file guard
above rather than at a missing mapped folder: the deposit has no 1890 file.
Two cases keep declared entries, each with a dated
`path_maps_reason` in its case file. AZEOHU's `cd` names a placeholder, which
is not an absolute path. G1UYL0 build_data has two reads whose trailing name
occurs twice in the deposit, and one of the folders is spelled differently
from the authors' folder. Widening R2 to settle either read would need a rule
beyond the unique trailing part.

