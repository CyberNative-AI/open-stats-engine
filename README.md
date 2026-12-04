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
do-file should use for relative data paths.

## Limits and affiliation

**Status: early.** Many commands are not built yet. Each one the engine lacks
stops the run with "not implemented".

Data comes in from `.dta` files and from comma-separated files through
`import delimited` and `insheet` ([what the reader does](docs/estimators/import-delimited.md)).
The reader splits on commas only: a file with a tab or semicolon outside quotes
stops with "not implemented" for now, and so does an integer that would lose digits.

Open Stats Engine is an independent project. It is not affiliated with,
endorsed by or sponsored by StataCorp LLC. Stata is a registered trademark of
StataCorp LLC; we use the name only to say which language the engine reads.

## How we measure it

One number: the share of commands from published replication packages that
the engine runs with output matching the authors' own logs. The public figure
comes from a held-out set whose expected outputs the people building the
engine do not read. The matching rules are in `docs/matching-rules.md`; each
change to them carries a date and a reason.

Anything the engine does not support stops with "not implemented". It never
prints a guessed number.

## Run tests and scores

From the repository root, run the unit tests.

```sh
.venv/bin/python \
  -m pytest -q tests/unit \
  -p no:cacheprovider
```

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
