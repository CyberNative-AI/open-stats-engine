# joinby

`joinby varlist using file` pairs every master row with every using row that
has the same values on the named keys. `unmatched(none)` keeps just those
pairs and is the default. `unmatched(master)`, `unmatched(using)` and
`unmatched(both)` also keep rows from the named side or sides when their
key has no counterpart.

For a matched pair, shared variables keep their master values. A row kept
from just one side has missing values for variables available only on
the other side. When retaining unmatched rows, the command adds `_merge`
with codes 1 for master only, 2 for using only and 3 for a pair.

The logged joins run quietly in the sense that they print no report.
The three following one-way tables in the [open replication deposit](https://doi.org/10.7910/DVN/G1UYL0)
show the variable name and a 30-character left rule. All display the
29-character label for outcome 3. The general one-way renderer uses that
label to size the table and retains its existing refusal when the longest
defined label is absent. The two author logs show the same join wording.

The engine assembles rows in key order but claims neither that order nor a
sort record: no open log reads row order after a join. Commands that read row
position refuse until a later sort on unique keys settles it. The joined rows
do not depend on input order, so inputs already marked unsettled pass the mark
on instead of refusing. The engine refuses storage widening without a
witnessed output and options other than `unmatched()`. The value-label name
attached to `_merge` is our own choice (`_merge`, or `_joinby_result` when an
earlier merge left a different `_merge` table); no open log shows it.
