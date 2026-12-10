# Programs with positional arguments

A do-file can store a named body with `program [define] name` and `end`.
Writing the name as a command runs that body. The call opens its own local
scope and can read and change globals. Local `0` holds the argument tail,
and numbered locals hold its words. `args` assigns those words to the listed
locals in order. Unfilled names get empty strings, and extra words stay
available through their numbered locals.

Definition text uses the numbered block echo shared with loops. A call echoes
the invocation and prints its output. Both layouts are visible in the
[HNPXO1 replication package](https://doi.org/10.7910/DVN/HNPXO1), file
14443889, around lines 321 and 535.

Use `program drop name` before replacing a definition. The HNPXO1 log shows
the captured drop of an absent name continuing silently, so the engine stops
if a later command inspects that attempt's return code. An uncaptured drop of
an absent name stops immediately. Built-in names, nested definitions,
recursive calls, semicolon-delimited bodies, program classes and return
commands are unsupported. Commands such as `syntax` and a body-level
`version` stop when reached.
