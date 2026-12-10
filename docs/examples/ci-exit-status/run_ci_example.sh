#!/bin/sh
# The caller. Runs the three do-files as separate CI jobs, then decides whether to release.
# Environment: OSE_SRC (repository root), OSE_PYTHON (python with numpy+scipy),
#              OUT (where results go, default ./out), ANALYSIS (data folder, default ./analysis)
# Exit status: 0 = release, 1 = withheld. Fails closed: a job counts as passed only if
# the gate exited 0 AND its result file is readable and says exit=0 / verdict=PASS AND the
# transcript it names exists, is not empty and matches the hash in that result file. The caller computes the
# hash itself and checks sha256sum's own status; an empty or missing digest never matches.
set -u
here=$(cd "$(dirname "$0")" && pwd)
: "${OSE_SRC:?set OSE_SRC to the repository root}"
OUT=${OUT:-$here/out}; ANALYSIS=${ANALYSIS:-$here/analysis}
mkdir -p "$ANALYSIS" "$OUT" || { echo "WITHHELD: cannot create the output or analysis folder"; exit 1; }
rm -f "$OUT/RESULT"
[ ! -e "$OUT/RESULT" ] || { echo "WITHHELD: cannot clear the previous RESULT file"; exit 1; }

# sha FILE -> prints the SHA-256 digest. Fails (nonzero, no output) unless sha256sum itself
# exited 0 and printed a 64-character hex digest; the status is not lost in a pipe.
sha() {
  s=$(sha256sum "$1" 2>/dev/null) || return 1
  s=${s%% *}
  case $s in *[!0-9a-f]*) return 1 ;; esac
  [ "${#s}" -eq 64 ] || return 1
  printf '%s\n' "$s"
}

# field FILE KEY -> value of KEY=... in a job's result file (empty if absent)
field() { sed -n "s/^$2=//p" "$1" 2>/dev/null | head -n 1; }

bad=0
jobs="supported early partial"
for job in $jobs; do
  # Each example do-file ends with   display "ci-done JOB"  . That line, printed last,
  # is the gate's evidence that the last command ran.
  sh "$here/ci_gate.sh" "$job" "$here/$job.do" "$ANALYSIS" "$OUT" "ci-done $job"; gate=$?
  r="$OUT/$job.result.txt"
  ok=0
  if [ "$gate" -ne 0 ]; then
    why="gate exit $gate"
  elif [ ! -f "$r" ] || [ ! -r "$r" ]; then
    why="result file missing or unreadable"
  else
    t=$(field "$r" transcript); want=$(field "$r" transcript_sha256)
    if [ "$(field "$r" verdict)" != PASS ] || [ "$(field "$r" exit)" != 0 ]; then
      why="result file does not say verdict=PASS exit=0"
    elif [ -z "$t" ] || [ ! -s "$t" ]; then
      why="transcript missing or empty"
    elif ! got=$(sha "$t"); then
      why="cannot compute the transcript's SHA-256"
    elif [ -z "$want" ] || [ "$got" != "$want" ]; then
      why="the digest recorded in the result file is absent or differs from the transcript"
    else
      ok=1
    fi
  fi
  [ "$ok" -eq 1 ] || { bad=$((bad+1)); echo "job $job not counted as passed: $why"; }
done

echo "--- transcript for each job, from its own result file"
for job in $jobs; do
  r="$OUT/$job.result.txt"; t=$(field "$r" transcript)
  if [ -n "$t" ] && [ -s "$t" ]; then
    echo "[$job] $t"; sed 's/^/    /' "$t"
  else
    echo "[$job] no readable transcript (result file: $r)"
  fi
done

if [ "$bad" -eq 0 ]; then
  if echo "RELEASE" > "$OUT/RESULT" && [ "$(cat "$OUT/RESULT" 2>/dev/null)" = RELEASE ]; then
    echo RELEASE; exit 0
  fi
  echo "WITHHELD: could not record RELEASE"; exit 1
fi
echo "WITHHELD: $bad of 3 jobs did not PASS"
echo "WITHHELD" > "$OUT/RESULT" 2>/dev/null
exit 1
