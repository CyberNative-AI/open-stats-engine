#!/bin/sh
# ci_gate.sh NAME DOFILE ANALYSIS_DIR OUT_DIR DONE_LINE
# Runs one do-file, keeps its own transcript, and prints ONE verdict line:
#   PASS | EARLY_EXIT | INCOMPLETE | FAIL | CRASH | INFRA
# DONE_LINE is the exact line the do-file's last command prints, for example the output
# of   display "ci-done NAME"   as its final command. Exit 0 is a clean exit, which also
# happens when the do-file stops at an `exit` of its own. Only exit 0 with DONE_LINE as
# the last printed line counts as PASS: that is the evidence that the last command ran.
# Exit status of this script: 0 only for PASS, and only after the job's result file
# has been written AND read back with the same verdict and transcript digest, and only if
# the transcript's SHA-256 was computed successfully (sha256sum exit 0, 64 hex characters).
# Every other path exits nonzero.
# Environment: OSE_SRC    folder holding engine/ (the repository root)
#              OSE_PYTHON python with numpy and scipy (default python3)
set -u
[ $# -eq 5 ] && [ -n "$5" ] || { echo "INFRA usage: ci_gate.sh NAME DOFILE ANALYSIS_DIR OUT_DIR DONE_LINE"; exit 64; }
name=$1; dofile=$2; dir=$3; out=$4; done_line=$5
py=${OSE_PYTHON:-python3}
# sha FILE -> prints the SHA-256 digest. Fails (nonzero, no output) unless sha256sum itself
# exited 0 and printed a 64-character hex digest; the status is not lost in a pipe.
sha() {
  s=$(sha256sum "$1" 2>/dev/null) || return 1
  s=${s%% *}
  case $s in *[!0-9a-f]*) return 1 ;; esac
  [ "${#s}" -eq 64 ] || return 1
  printf '%s\n' "$s"
}
mkdir -p "$out" || { echo "INFRA $name cannot create the output folder"; exit 70; }
out=$(cd "$out" && pwd) || { echo "INFRA $name cannot enter the output folder"; exit 70; }
dofile=$(cd "$(dirname "$dofile")" 2>/dev/null && pwd)/$(basename "$dofile")
t="$out/$name.transcript.log"; e="$out/$name.stderr.txt"; r="$out/$name.result.txt"
# A transcript left by an earlier job must never be read as this job's:
# the old files must be gone, or the job does not run.
rm -f "$t" "$e" "$r"
if [ -e "$t" ] || [ -e "$e" ] || [ -e "$r" ] || [ -L "$t" ] || [ -L "$e" ] || [ -L "$r" ]; then
  echo "INFRA $name could not clear the previous output for this job; not run"; exit 71
fi
PYTHONPATH="$OSE_SRC/engine" "$py" -m ose run "$dofile" --cwd "$dir" --transcript "$t" 2>"$e"
code=$?
do_sha=$(sha "$dofile") || do_sha=none
if [ ! -s "$t" ]; then
  verdict=INFRA; why="missing or empty transcript: the engine did not start, or the transcript could not be saved (exit $code)"
  t_sha=none; last=none
else
  last=$(tail -n 1 "$t")
  # The last line the do-file printed: skip blank lines and the closing bare prompt.
  printed=$(grep -v -e '^$' -e '^\. *$' "$t" | tail -n 1)
  if ! t_sha=$(sha "$t"); then
    t_sha=none
    verdict=INFRA; why="the transcript exists but its SHA-256 could not be computed (engine exit $code); the transcript cannot be verified"
  else
  case $code in
    0) case $last in
         "** ose:"*) verdict=INFRA; why="exit 0 but the transcript ends with an engine error line" ;;
         *) if [ "$printed" = "$done_line" ]; then
              verdict=PASS; why="clean exit, and the do-file's last command printed its completion line"
            else
              verdict=EARLY_EXIT; why="clean exit (0), but the completion line is not the last printed line: the do-file ended before its last command, for example at an exit of its own"
            fi ;;
       esac ;;
    1) verdict=FAIL;       why="stopped on a runtime error, or the engine could not find or open the do-file" ;;
    2) verdict=INCOMPLETE; why="stopped on an unsupported command" ;;
    3) verdict=CRASH;      why="the engine reported exit 3: an internal failure" ;;
    *) verdict=INFRA;      why="unexpected exit status $code" ;;
  esac
  # A PASS needs a verifiable do-file hash too: the result file must tie the run to its input.
  if [ "$verdict" = PASS ] && [ "$do_sha" = none ]; then
    verdict=INFRA; why="the do-file's SHA-256 could not be computed; the run cannot be tied to its input"
  fi
  fi
fi
stderr_text=""; [ -r "$e" ] && stderr_text=$(tr '\n' ' ' < "$e")
# Write the result, then read it back. A failed write or a result that does not
# say the same verdict turns the job into INFRA and a nonzero exit, never a PASS.
if ! {
  echo "job=$name"; echo "dofile=$dofile"; echo "dofile_sha256=$do_sha"
  echo "exit=$code"; echo "verdict=$verdict"; echo "why=$why"
  echo "transcript=$t"; echo "transcript_sha256=$t_sha"; echo "transcript_last_line=$last"
  echo "done_line=$done_line"
  echo "stderr=$stderr_text"
} > "$r" 2>/dev/null || ! grep -qx "verdict=$verdict" "$r" 2>/dev/null || ! grep -qx "transcript_sha256=$t_sha" "$r" 2>/dev/null; then
  echo "INFRA $name exit=$code result file could not be written or read back (engine verdict was $verdict); treat as failed"
  exit 72
fi
echo "$verdict $name exit=$code transcript=$t"
[ "$verdict" = PASS ]
