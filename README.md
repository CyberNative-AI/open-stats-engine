# Open Stats Engine

Open Stats Engine is a free engine for do-files written for Stata. Give it an
unmodified do-file and its data, and it aims to reproduce the author's results
on a laptop, in CI or in a
[local browser workspace](https://github.com/CyberNative-AI/open-stats-engine/tree/main/web#readme).

## Run from source

From the repository root, use Python 3.11 or newer and a shell such as Bash.

```sh
python3 -m venv .venv
.venv/bin/pip install \
  numpy scipy pytest
```

The next block writes a CSV with the values 2, 4 and 6 and a do-file that
summarizes them. `PYTHONPATH=engine` loads the engine from this checkout.

```sh
(
  set -e
  sample=$(mktemp -d)
  printf 'x\n2\n4\n6\n' \
    > "$sample/values.csv"
  cat > "$sample/summary.do" <<'DO'
import delimited "values.csv"
summarize x
DO
  PYTHONPATH=engine \
    .venv/bin/python -m ose run \
    "$sample/summary.do" \
    --cwd "$sample"
)
```

In the `summarize x` output, the `x` row should show **3 observations**,
**mean 4**, **standard deviation 2**, **min 2** and **max 6**.

For your own run, replace the do-file path and set `--cwd` to the folder the
do-file should use for relative data paths. For a replication example with
real data, [replay Figure C.2](#replay-figure-c2).

Exit 0 means a clean exit: the do-file ran to its last line, or stopped at an
`exit` of its own; 1 a runtime error or a do-file that could not be found; 2
an unsupported command, where the run stopped; 3 an internal failure. Add `--transcript /abs/path/FILE.log` to keep the log.
`docs/examples/ci-exit-status/` shows a CI job that releases only when every
do-file's last command ran.

If the do-file uses an absolute directory from the author's computer, give
the CLI its local equivalent with `--path-map 'AUTHOR=LOCAL'`. For example,
`--path-map 'D:\Projects\Study=replication'` directs paths under that author
directory to `replication` under the starting `--cwd`. Repeat the option for
other directories. The longest matching directory prefix takes precedence.
The map applies to file reads, writes and directory commands. The CLI reports
the bindings on stderr and echoes the do-file as written. If an unmapped
read or `cd` fails on an absolute author path, the CLI checks for the
longest matching path suffix under the starting `--cwd`. One match produces
a `--path-map` hint on stderr. If several paths match, stderr lists them.
Confirm the directory against the package before rerunning with the map.

## Replay Figure C.2

Download `conjointanalysis.do` and `conjoint_all.dta` into a new working
folder.
[Qi and Dorssom’s replication deposit](https://doi.org/10.7910/DVN/9N6PBH)
also contains the authors’ `conjointanalysis.log`. **Keep their log outside
the working folder.** Line 2 of the do-file writes a new log of the same name
and replaces any copy there.

Create both output directories and run from the engine repository root:

    mkdir /path/to/deposit/Figures /path/to/deposit/Tables
    PYTHONPATH=engine .venv/bin/python -m ose run /path/to/deposit/conjointanalysis.do --cwd /path/to/deposit

The run reaches the last line with exit code 0. It writes 18 figures under
`Figures` and two tables, `Tables/c9.txt` and `Tables/c10.txt`. Every command
in this do-file matches the authors' log under the
[matching rules](docs/matching-rules.md).

Open `/path/to/deposit/Figures/choice_ideo_amce.png`. Line 117 writes this
3024 × 864 PNG.

In the **Conservative** panel, find **Distribution of tax burden**. The hollow
ring at 0 on **Progressive taxes** marks the reference level. The filled dot
on **Regressive taxes** is −0.108 (95% CI −0.139 to −0.078). Averaged over
the other attributes, conservatives chose proposals with regressive taxes
about 11 percentage points less often than proposals with progressive taxes.

## Limits and affiliation

**Status: early.** Many commands are not built yet. Each one the engine lacks
stops the run with "not implemented".

**A finished run can still be wrong.** On some lines this version gives a wrong
result with no message. For example, it ignores the condition in
`use id wage year using "panel.dta" if year > 2000` and loads every row. Work
on a copy of your data, and compare the row count and the results with the
original analysis. (Corrected December 2026: this README used to say the engine
never prints a guessed number.)

Data comes in from `.dta` files and from delimited text files through
`import delimited` and `insheet` ([what the reader does](docs/estimators/import-delimited.md)).
Without `delimiters()` the reader splits on commas, and a file with a tab or
semicolon outside quotes stops with "not implemented"; `delimiters(";")` or
`delimiters(tab)` reads it. An integer that would lose digits also stops.

Open Stats Engine is an independent project. It is not affiliated with,
endorsed by or sponsored by StataCorp LLC. Stata is a registered trademark of
StataCorp LLC; we use the name only to say which language the engine reads.

## Commands that stop today, and what to type instead

Lessons written for Stata often begin with commands the engine does not run
yet. The run stops at that line, and the lines after it do not run. Anything
printed before the stop is only part of what the do-file would show. The
common stops, on the engine this README ships with:

| The run stops with | Type this instead |
|---|---|
| `not implemented: command sysuse` (or `webuse`) | Download the lesson's `.dta` (most lessons link it) into the `--cwd` folder, then `use name.dta, clear` |
| `file https://… not found` | Download the file into the `--cwd` folder, then `use name.dta, clear` |
| `not implemented: list of … with display format …` (or `display with display format …`) | Before `list`, give each variable you list the automatic format for its storage type: `%8.0g` for `byte` and `int`, `%12.0g` for `long`, `%9.0g` for `float`, `%10.0g` for `double`, and `%18s` for a `str18` text variable. In the lessons' `auto.dta` that is `format price %8.0g`, `format headroom %9.0g` and `format make %18s`; `list make price in 1/5` and `display price[1]` then print. The numbers are the same; the table prints them without thousands commas and right-aligns the text. A variable with value labels (`foreign`, `race`) still stops `list`, and so does a `double` holding decimals. |
| `not implemented: describe of a dataset with a label or notes` | Put `label data ""` on the line before `describe`. If `describe` still stops with this same message, the dataset carries notes (the lessons' `auto.dta` and `nlsw88.dta` do), and this build cannot show its variable table. If it stops with a different message, that is a separate limit of this build. In either case you can try `summarize` for counts of numeric observations; a text variable it lists shows 0, however many of its cells are filled. `summarize` has limits of its own: for example, it stops when it cannot shorten a long variable name to a 12-character form that differs from every other name. |
| `not implemented: codebook at this line width` | Add `--linesize 91` to the `ose run` line and name numeric variables: `codebook age`. The flag sets the starting width (90 characters); a `set linesize` line in the do-file replaces it. If `codebook` still stops with this message, put `set linesize 90` on the line just before `codebook`. This works only for the numeric layouts this build has matched, such as whole numbers like ages; another layout stops with a `codebook …` message that names the variable. A variable with nine or fewer distinct values needs a value label on every value (otherwise: `codebook requires labels for each category of …`), and one with ten or more must have no value label. |
| `not implemented: command browse` | Delete the line: it opens a window in Stata and prints no numbers |

The run's last line names the command, `** ose: unsupported: <command>` (for a missing file, `** ose: error: file … not found`).
Stopped on a different line? Open an [issue](https://github.com/CyberNative-AI/open-stats-engine/issues/new/choose).
Issues are public. Share the smallest command and output that show the stop,
on generated data if you can. Leave out private data and excerpts from it,
credentials, private links, and the part of any URL after `?` (the engine
prints the URL back in its messages). Do not paste manual or help text (see the
clean-room rules below). Include the line, what the engine printed, the engine
commit (`git rev-parse HEAD` in a clone, or `unzip -z` on the downloaded ZIP)
and, if you were following one, the public lesson's URL.

## How we measure it

We count the share of commands from published replication packages that the
engine runs with output matching the authors' own logs. The matching rules are
in `docs/matching-rules.md`; each change to them carries a date and a reason.

**On published studies kept from the people building the engine, 1.1% to 2.1%
of commands match, and no study matches from start to finish.** There are three
such sets, and the people building the engine do not read their expected
results. Counted in December 2026 on the engine in this version:

| Set | Commands matched | Share | Whole studies matched |
|---|---|---|---|
| First | 222 of 15,415 | 1.4% | 0 |
| Second | 157 of 7,521 | 2.1% | 0 |
| Third | 49 of 4,589 | 1.1% | 0 |

A run ends at the first command the engine cannot run, and every command after
it counts as not matched.

On the studies we built with, 3,838 of 6,709 commands match (57.2%), 3,302 of
them strictly, with 65 counted `WRONG`, across 48 cases in 27 packages. Do not
expect that share on your own do-file.
[Known differences](docs/known-differences.md) lists each of the 65 by case
and line, with what differs: 41 are layout or wording from another release
with every number equal, 1 is one number in the seventh significant digit,
10 report on the authors' own computer, 4 compare a deposited do-file with a
different run, and 9 differ from the data import on. It also names the one
place where the engine now refuses a fit instead of printing it.

A command the engine does not have stops the run with "not implemented". A run
that finishes can still be wrong: see [Limits](#limits-and-affiliation).

## Run tests and scores

From the repository root, run the unit tests.

```sh
.venv/bin/python \
  -m pytest -q tests/unit \
  -p no:cacheprovider
```

A set run skips a case whose file marks it opt-in (the two `dv-R7RYIV`
cases, whose files include IPUMS International extracts under individual
licences): it prints one `skipped <id>` line each, downloads none of its files
and lists it as `skipped_opt_in`, outside the score; name it with `--case` to
run it.

To score one case, use its ID (the file name under `tests/cases/open/`
without `.json`). This downloads only that case's package.

```sh
.venv/bin/python \
  harness/run.py --set open \
  --case \
  dv-HNPXO1-15_figure_a1
```

To score the full open set, use the command below. The first run downloads
every package in the set, so it needs network access and disk space.

```sh
.venv/bin/python \
  harness/run.py --set open
```

The harness prints the aggregate score and writes it to `out/score.json`.
Open `out/results.json` for per-command results. Exit code `0` means the
harness completed, not that the case matched. For a one-case run,
`cases_fully_matched: 1` means the scorer credited the whole case.
`AMBIGUOUS` means the output matched, but the scorer could not read the
command's echo in one of the two logs, so it cannot confirm which command
produced that output; the command earns no credit. See the
[matching rules](docs/matching-rules.md).

Test cases are pointers, not files. The harness downloads each author's
package from its archive at test time, checks its SHA-256 and keeps it in
`$OSE_CACHE` (default `~/.cache/open-stats-engine`). Log matching uses the
wording table shipped at `harness/wording-table.tsv`.
`score.json` names its hash under `wording_table`.

If a case's input can't be fetched, the harness skips that case, runs the
others and exits `1`. It still writes both reports. In `results.json` the
skipped case has `status fetch_failed`, and its `stderr` names the Dataverse
file ID and the reason: `the download failed` or `sha256 mismatch`. `score.json`
lists the skipped cases under `fetch_failed`, and its score covers only the
cases that ran, so don't compare it with a full-set score. If the download
failed because you were offline or the archive was down, run the same command
again once it's reachable. Once a run starts, the harness clears the previous
reports from its output folder. An unmatched `--case` ID, including an empty
string, exits `2` before changing the output folder. The error lists close
IDs when it finds any. Omit `--case` to run the entire set.

Each case runs on private copies of its files, read-only, so a run never
changes the cache. When the do-file saves over a deposited dataset with a
literal file name, that file's copy is writable and the replay's own save
replaces it. If the do-file both reads and saves that file in an order the
harness can't settle before the run (inside a loop, a braced block, a
program or a nested do-file, or behind a guard that may skip the save), the
case is not run: it has `status staging_refused`, its `stderr` names the
file and the do-file lines, `score.json` lists it under `staging_refused`,
and the harness exits `1` after running the others.

The engine runs on the Python that runs `harness/run.py`, unless the
environment variable `OSE_PYTHON` names another one. When it does, the harness
says so on its first line of error output, and every case in `results.json`
has `engine_python: OSE_PYTHON` (otherwise `default`). If a case with
`engine_python: OSE_PYTHON` reports a missing module, check the Python named
by the override. A relative `OSE_PYTHON` is read from the folder
you run the harness in. If the harness can't start that Python at all, each
case has `status not_started`, its `stderr` says why in one line, the score
leaves those cases out and the harness exits `1`. To run without the
variable, put `env -u OSE_PYTHON` in front of the same command. In a
case's engine `stderr`, the harness replaces the paths to your clone,
the harness work folder and your home folder with `<repo>`, `<work>` and `~`.

## Report a run result

If you tried an example or ran your own do-file, you can share the result in
[GitHub Issues](https://github.com/CyberNative-AI/open-stats-engine/issues).
Include the engine commit: `git rev-parse HEAD` in a clone, or `unzip -z` on
a downloaded ZIP. If the ZIP is gone, say the commit is unknown and give the
download link and roughly when you downloaded it, with your time zone. Also
include your Python version and operating system
(`.venv/bin/python --version; uname -sr`), the numpy and scipy versions
(`.venv/bin/python -m pip freeze | grep -iE '^(numpy|scipy)=='`), the command
or the smallest example you can share, and the output you saw or the first
error. If it failed, say what you expected to happen. Use a small generated
example in place of private data, remove personal paths and credentials from
any log excerpt, and do not paste manual or help text (see the clean-room rules
below).

## Layout

- `engine/ose/` the engine (`lexer`, `macro`, `expr`, `syntax`, `interp`, `dta`, `fmt`, `commands/`)
- `harness/` case fetching, log matching (`logmatch.py`) and the runner (`run.py`)
- `tests/cases/open/` open cases: archive, DOI, licence, retrieval date and hashes
- `tests/unit/` unit tests
- `corpus/` scripts that find public replication packages, and `corpus/CENSUS.md`
- `docs/decisions.md` architecture, `docs/matching-rules.md` scoring rules,
  `docs/estimators/` the algorithm and source behind each estimator
- `web/` the browser workspace (the engine under Pyodide)

## How it was written

AI agents working for CyberNative AI LLC wrote nearly all of this code and its
documentation, under rules the company set and reviews. Copyright protection
for machine-written code may be limited. Whatever rights we hold, we license
under Apache-2.0.

## Clean-room rules

These bind everyone who contributes. `CONTRIBUTING.md` says how to sign off.

1. Never install, run, trial or remotely use Stata or any StataCorp program.
2. Never read or copy StataCorp files (`.ado`, `.mata`, `.sthlp`, `.dlg`,
   datasets) from any source.
3. Public documentation may be read to learn what a command does, and cited by
   URL. Never save manual or help text in the tree, on a working machine or in
   a prompt. Write code, docs, messages and tests in our own words. Names of
   commands, options and functions and the layout of numeric output are
   functional and may match.
4. Output layouts are learned from authors' published logs and pinned by tests.
5. Every test case records archive, DOI, licence, retrieval date and hashes.
   Authors' logs and data are never stored in the tree or shipped in a release.
6. A contribution whose origin cannot be traced does not merge.
7. Unsupported input fails with "not implemented". Never print a guessed number.

If you find a possible breach (a file of unknown origin, pasted manual text),
stop that piece and tell the maintainers what you found and where.

## Licence

Apache License 2.0, see `LICENSE` and `NOTICE`. Copyright 2026 CyberNative AI LLC.
Each replication package keeps its authors' licence, recorded in its case file.
