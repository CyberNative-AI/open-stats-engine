# matrix: build, fill, copy from results, name rows and columns, join

**Status (2026-11-26):** implemented in `engine/ose/commands/matrix.py`. Source: the open packages JBOGC9
(doi:10.7910/DVN/JBOGC9; price-effects and descriptive-statistics logs), HNPXO1 (doi:10.7910/DVN/HNPXO1;
`00_main`, `14_figure5_placebo`) and 9N6PBH (doi:10.7910/DVN/9N6PBH). Every other form is `Unsupported`.

```
matrix tab = J(`n', 3, .)
forvalues i = 1/`n' {
    matrix tab[`i', 1] = `est'
}
matrix src = r(Table)
matrix all = all, tab
matrix rownames tab = $labels
matrix colnames tab = est se tval
capture matrix drop tab src
display el(tab, 1, 2) + rowsof(tab) + tab[2, 3]
```

`matrix` is accepted as `mat`, `matri` and with the optional word `define` (`matrix define A = …`).

## Forms

| Form | What it does |
|---|---|
| `matrix A = J(r, c, v)` | `r` by `c`, every cell `v`; `r`, `c` positive whole numbers, `v` any scalar expression (missing `.` and `.a`…`.z` kept) |
| `matrix A = B` | copy of matrix `B` |
| `matrix A = B'` | transpose, row and column names swapped |
| `matrix A = (1, 2 \ 3, 4)` | literal; every element is a scalar expression (scalars, macros, `r()`, `_b[x]`, missing) |
| `matrix A = (B, C)` or `B, C` | columns joined; `B` and `C` need the same number of rows |
| `matrix A = (B \ C)` or `B \ C` | rows joined; same number of columns. `\` binds looser than `,`; parentheses nest |
| `matrix A = e(name)` | copy of a stored estimation matrix: `e(b)` (1 by k), `e(V)` (k by k), and any other matrix an estimator stored (for `estpost tabstat`: `e(count)`, `e(mean)`, `e(sd)`, `e(min)`, `e(max)`) |
| `matrix A = r(name)` | copy of a stored `r()` matrix. No engine command stores one yet; the form is ready for the first |
| `matrix A[i, j] = exp` | one cell; `exp` is a scalar expression (scalars, macros, other cells); `i`, `j` expressions |
| `matrix rownames A = a b c`, `matrix colnames A = …` | names; one simple name per row or column |
| `matrix drop A B`, `matrix drop _all` | removes matrices; an unknown name stops with r(111) and drops nothing |

In expressions (`generate`, `replace`, `display`, `scalar`, `local x = …`, `` `=…' ``, `if`): `A[i, j]`,
`el(A, i, j)`, `rowsof(A)`, `colsof(A)`. `el`, `rowsof` and `colsof` also take `e(b)`, `e(V)` and any stored
matrix by name, as in `colsof(e(b))`. The indexes are single numbers, never variables (`A[_n, 1]` is
`Unsupported`). A whole-number index outside the matrix stops with r(3301). A name used with a bare subscript
(`A[3]`) means the variable if there is one, and is otherwise `Unsupported`.

## Storage

One session table, `it.matrices`, separate from scalars (`scalar A = 5` and `matrix A = …` coexist; `display A`
reads the scalar). Cells are float64 in the engine's missing encoding, so `.` and `.a` survive copies, joins and
reads and follow the usual missing rules in arithmetic. Every form copies, so a copy never changes when its source
does: `matrix b = e(b)` keeps the first regression's coefficients after the next `regress`. `e(b)` and `e(V)` copies are
bit-identical to the stored arrays, and a cell read back through `display`, `scalar` or `generate` keeps every
bit (the local-macro round trip in `local coef = _b[x]` then `results[r, 1] = `coef'` is exact too).

`clear all` empties the table; plain `clear` does not. Both are stated rules, not witnessed: no open log has a
matrix alive across either command. Redefining a name replaces it without a drop,
as HNPXO1 does with `results`.

## Names

The JBOGC9 descriptive log prints a joined matrix whose named columns are followed by one column named `c1`: the
unnamed one-column `J()` matrix joined last keeps its own default name. The rule used: when a join has any named piece, the names
along the joined axis are the pieces' names end to end and an unnamed piece adds its own `c1`, `c2`, …. When no
piece has names, the join has none (defaults count along the result). Names on the other axis come from the
first piece. Only the first rule is witnessed; the others cannot be seen from outside (`matrix list` prints names
only for the one form below, and `estout matrix()` is refused).

### Column equation and `matrix list`

`esttab`'s `r(coefs)` carries one column equation name, `active`. A plain copy (`matrix A = r(coefs)`, `matrix B =
A`) and a row join (`matrix C = A \ B` when every piece has the same equation) keep it; a column join, a transpose
or a row join with a piece that has none refuses.

`matrix list NAME` prints only such a matrix, with both name sets, and only when it fits the line size. The layout is
the QQGCLX author log's two lists (16 x 4 and 8 x 3, log lines 3306-3380): a blank line, `name[rows,cols]`,
the equation line, the column-name line, then one row per line, the row name left-aligned and each cell right-aligned
in 12 columns. The equation line puts each `active:` one character to the right of its column. Cells: a magnitude
from 1.8e-5 to below 1 prints eight decimals with trailing zeros and the leading zero dropped (`-.04172365`, `.0263519`,
`.00002417`); from 1e-9 up to 8.2e-6 it prints a three-decimal mantissa and a two-digit exponent (`4.812e-07`). The 88
logged cells are the witness for these rules. Zero, values from 1, the gap between 8.2e-6 and 1.8e-5, a cell that
rounds to magnitude 1, a mantissa that would end in zero and missing values refuse, as does `matrix list` with options or of a matrix without an equation.

`e(b)` copies carry the column names the estimator stored (`x z _cons`); `e(V)` carries them on both axes.
Row names of `e(b)` are not recorded. Names must be simple (letters, digits, `_`, at most 32). A count
different from the number of rows or columns, an equation name `eq:x` and any other character are `Unsupported`
(what the language does is unwitnessed).

## Errors

| Situation | Result |
|---|---|
| `matrix A = e(b)` with no estimation | r(301) |
| `matrix A = e(x)` or `r(x)` that is not a matrix; unknown matrix in any form | r(111) |
| join of unequal rows or columns | r(503) `conformability error` |
| cell index outside the matrix, zero, negative or missing | r(3301) `subscript invalid` |
| string value in a cell or `J()` | r(109) |
| name longer than 32 characters or not a name | r(198) |

The return codes and messages for these are written from the language's documented behaviour; no open log shows
one, so the wording is unwitnessed. Dimension of `J()` beyond 25 million cells is refused.

## Matrix columns in the dataset

`svmat double A, name(prefix)` appends numeric double variables `prefix1`, `prefix2`, … in matrix
column order. It places matrix row 1 in the first current observation and fills observations after
the last matrix row with system missing. It preserves existing variables, observation order and the
source matrix. The new variables use the engine's default double format and empty variable labels.
The original QQGCLX Figure 6 replay witnesses the positional transfer with a 16-by-4 matrix and the
missing tail with an 8-by-3 matrix in 16 observations. Variable labels and display formats are
outside that witness.

The command requires a nonempty stored matrix that fits the current observation count and a known
observation order. It checks all names for length and collisions before adding any column. Existing
variable names return r(110). Other storage types, omitted storage, `names()` and special naming
modes such as `name(col)`, qualifiers, extra options and shapes requiring new observations refuse.

## Unsupported (exit 2)

`matrix list` of anything but the equation form above, `matrix dir`, `matrix accum`, `glsaccum`,
`svd`, `symeigen`, `input`, `roweq`, `coleq`, `score`, any matrix algebra (`*`, `+`, `-`, `/` or a function such
as `inv()`, `syminv()`, `det()`, `diag()` on matrices), `matrix A = 5` (a bare scalar), a non-integer index,
`mkmat`, `svmat` outside the form above, `matlist`, and Mata (`mata:`) of any kind.

## Independent check

Matrix building does no arithmetic, so `tests/unit/test_matrix.py` compares element by element against values written
out by hand, and compares `e(b)`/`e(V)` copies as raw bits against the arrays the estimator stored. What the check
cannot catch: a wrong name or return code that the language would print differently (see Names and Errors), and
anything that a form's printed layout would show, because nothing prints.
