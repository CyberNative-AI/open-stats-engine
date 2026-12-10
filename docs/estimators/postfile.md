# postfile, post, postclose, postutil clear

**Status (2026-11-25):** implemented in `engine/ose/commands/post.py`. Source: the open cases
`dv-51WMNS-replication` (doi:10.7910/DVN/51WMNS; three post blocks) and the HNPXO1 package
(doi:10.7910/DVN/HNPXO1; five logs, 12 post commands). Every other form is `Unsupported`.

A do-file builds a dataset one row at a time and reads it back:

```
tempfile f
tempname h
postfile `h' str30 name double mean int n using `f', replace
post `h' ("x") (r(mean)) (r(N))
postclose `h'
use `f', clear
```

## Forms

| Command | What it does |
|---|---|
| `postfile h [type] name … using file [, replace]` | opens handle `h`, declares the columns, writes nothing yet |
| `post h (exp) (exp) …` | one row; every expression is in parentheses and is evaluated when the command runs |
| `postclose h` | writes the `.dta` (zero observations if nothing was posted) and closes `h` |
| `postutil clear` | closes every open handle and writes nothing |

The file name gets `.dta` when it has no extension. A file that exists needs `replace`; without it the command
stops with r(602).

## Types

`str1`…`str2045`, `byte`, `int`, `long`, `float`, `double`. A name with no type is `float`.
**A type covers the one name, or the parenthesised group, it is attached to**: `double mean sd` makes `mean`
double and `sd` float; `double(mean sd)` makes both double. The open logs that print a posted value give every variable its own type or
a parenthesised group. No open log prints a value from a bare name after a typed one, so that reading is
unwitnessed. The 51WMNS appendix has such lists (a `double` followed by six or more bare names) and only writes them
to a spreadsheet; with the reading above, only the first name after `double` is stored as double.

## Values

Each expression is evaluated by the ordinary expression code, then stored at the column's type.

| Type | Stored value |
|---|---|
| `double` | the evaluated value, every bit |
| `float` | rounded to the nearest 4-byte float, as `generate` does |
| `byte` `int` `long` | must be a whole number inside the type's range (missing `.` is allowed); anything else stops with r(198) |
| `str#` | a string no longer than `#` bytes; a number gives r(109), a longer string r(198) |

A numeric column given a string, or a string column given a number, stops with r(109). A wrong number of
expressions, an unknown or already-open handle, and a duplicate or invalid column name stop with r(198) (the
duplicate name with r(110)). The vendor's numbers for the cases the logs do not show are not copied; the messages
say what is wrong.

## Notes printed

`postfile … using <tempfile>, replace` on a tempfile that does not exist yet prints `(file <path> not found)`, as
`save … , replace` does. It is printed for tempfiles only: no open log shows `replace` on another new file.
The engine's temporary path differs from the machine path in an author's log. The matching rules treat
`St<digits>.<digits>`-style temporary names as equal, but not the `S_<digits>.<digits>` names that the 51WMNS
machine gives its temporary files, and they join a wrapped note only after `save`. Until the rules cover these
notes, each one counts as a mismatch. No open case reaches a post command yet (2026-11-25), so the rule change
waits for the first case that does.

## Unsupported (exit 2)

`every()`, `postutil dir`, `strL`, `post` with an expression outside parentheses, and frames.
