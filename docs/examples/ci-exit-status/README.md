# Let a CI job tell a finished do-file from a partial one

A do-file that stops halfway still leaves a transcript, and the transcript can look fine at a glance.
The exit status says how the run ended, and a completion line printed by the do-file's last command
says that the last command ran. This example runs three do-files as three CI jobs, keeps each job's own
transcript, and lets the release go ahead only if every one of them finished.
`tests/unit/test_example_ci.py` runs the recipe below on each change to the engine.

## What the exit status means

| Exit | Verdict here | What happened |
|---|---|---|
| 0, completion line printed last | PASS | a clean exit, and the do-file's last command ran |
| 0, completion line missing | EARLY_EXIT | a clean exit before the last command, for example at an `exit` in the do-file |
| 1 | FAIL | it stopped on a runtime error, for example a variable that does not exist, **or the engine could not find or open the do-file**. Check the path first |
| 2 | INCOMPLETE | it stopped on a command or option the engine does not support. Nothing after it ran |
| 3 | CRASH | the engine failed inside |
| any, no transcript | INFRA | the engine never started (numpy or scipy missing, transcript folder missing) or could not save the transcript |

Exit 0 is a clean exit, not proof that the last line ran: an `exit` in the middle of a do-file also ends it with 0,
by design. So each do-file here ends with `display "ci-done NAME"`, and the gate passes a job only when that line is the
last thing the transcript printed. A `capture` in front of an unsupported command does not turn a 2 into a 0:
the engine refuses to guess what the command would have done.

## What is in this folder

- `make_dofiles.sh`: writes the three do-files next to itself. In your own CI, this is where your do-files come in;
  end each one with `display "ci-done NAME"`.
  - `supported.do`: three supported commands, then the completion line. Expect exit 0 and PASS.
  - `early.do`: the same three, then a bare `exit`, then the completion line, which never runs. Expect exit 0 and EARLY_EXIT.
  - `partial.do`: the same three, then `shell`, which the engine refuses by design, then lines that must never run. Expect exit 2.
- `ci_gate.sh NAME DOFILE ANALYSIS_DIR OUT_DIR DONE_LINE`: one job. Runs one do-file and prints one verdict line.
  `DONE_LINE` is the exact line the do-file's last command prints (here `ci-done NAME`).
  It writes `NAME.transcript.log`, `NAME.stderr.txt` and `NAME.result.txt` (the do-file's SHA-256, the exit status, the verdict, the transcript path and its SHA-256, the completion line it looked for).
  It exits 0 only for PASS, and only after the result file has been written and read back.
- `run_ci_example.sh`: the caller. Runs the three jobs, prints each transcript by reading its path from that job's result file, and writes `RELEASE` or `WITHHELD` to `OUT/RESULT`.
  A job counts as passed only if the gate exited 0, the result file says `verdict=PASS` and `exit=0`, and the transcript it names matches the recorded SHA-256.
  Anything missing or unreadable counts as failed.

The scripts are plain POSIX `sh`. They need `sed`, `grep`, `sha256sum`, `tail` and `tr`, and they do not need to be executable.

## Run it

You need Python 3.11 or newer with numpy and scipy (the virtual environment from the top-level README works) and a copy of this folder.
Use a copy: the run writes the do-files, `out/` and `analysis/` inside it. Use absolute paths for all three settings.

<!-- recipe:start -->
```sh
SRC=${SRC:-/path/to/repo-root}        # folder that contains engine/
PY=${PY:-/path/to/python}             # python 3 with numpy and scipy
EX=${EX:-/path/to/copy-of-example}    # your copy of the example/ folder
rc=0
( cd "$EX" || exit 125; sh make_dofiles.sh || exit 125; OSE_SRC="$SRC" OSE_PYTHON="$PY" OUT="$EX/out" ANALYSIS="$EX/analysis" sh run_ci_example.sh ) || rc=$?
echo "caller exit=$rc"
exit "$rc"
```
<!-- recipe:end -->

Run it as a CI step or as a script (`sh recipe.sh`). It ends with `exit`, so do not paste it into a terminal you want to keep.

## What you should see

```
PASS supported exit=0 transcript=…/out/supported.transcript.log
EARLY_EXIT early exit=0 transcript=…/out/early.transcript.log
job early not counted as passed: gate exit 1
INCOMPLETE partial exit=2 transcript=…/out/partial.transcript.log
job partial not counted as passed: gate exit 1
--- transcript for each job, from its own result file
…
WITHHELD: 2 of 3 jobs did not PASS
caller exit=1
```

The early transcript ends at `. exit`, with no `ci-done early` line. The partial transcript ends like this,
and nothing after `shell` is in it:

```
. shell echo hello
ose: not implemented: command shell
r(199);

end of do-file
** ose: unsupported: shell
```

The recipe exits with the caller's status: `0` release, `1` withheld. `125` means the folder in `EX` could not be entered or the do-files could not be written, and the caller never ran
(the line still reads `caller exit=125`; read the number, not the label). The status is caught with `|| rc=$?`,
so the line prints and the exit happens even when the runner uses `set -e`. A runner that fails a step on a nonzero status
will fail this one, which is the point: a partial run is not a result.

## Limits

1. Exit 1 covers a runtime error, a do-file that cannot be found or opened, a Python without numpy or scipy, and a
   `--transcript` folder that does not exist. The last two leave no transcript, which is how the gate tells them apart (INFRA).
   A caller that reads only the status cannot.
2. The completion line is evidence only if it is the do-file's last command and nothing earlier prints the same line.
   Pick a line no other command in the file prints.
3. A relative `--transcript` path is taken from the directory you run the command in, not from `--cwd`. Use absolute paths.
4. Tested with dash and bash on Linux, with GNU `sha256sum`. Not tested: Windows, macOS (which ships `shasum`, not `sha256sum`), a hosted CI service, several jobs sharing one analysis folder, and do-files that read data.
