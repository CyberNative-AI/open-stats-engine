#!/bin/sh
# Writes the three example do-files next to this script. In your own CI, put your do-files here instead.
set -eu
here=$(cd "$(dirname "$0")" && pwd)

cat > "$here/supported.do" <<'EOF'
* Supported: every command is implemented. Expect exit 0 with the completion line last: PASS.
set obs 4
generate x = 2 * _n
summarize x
display "ci-done supported"
EOF

cat > "$here/early.do" <<'EOF'
* Early: a bare exit ends the do-file cleanly (exit 0) before its last command: EARLY_EXIT.
set obs 4
generate x = 2 * _n
summarize x
exit
display "ci-done early"
EOF

cat > "$here/partial.do" <<'EOF'
* Partial: the first three commands are supported, `shell` is refused by design, so it always stops here. Expect exit 2.
set obs 4
generate x = 2 * _n
summarize x
shell echo hello
display "this line must never run"
display "ci-done partial"
EOF
