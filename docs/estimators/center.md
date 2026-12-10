# center (community package)

`center varlist` adds one variable per listed variable, named `c_<name>`, holding the variable
minus its mean. Code: `engine/ose/commands/center.py`. Tests: `tests/unit/test_center.py`.

## What we compute

For each variable x with non-missing rows R: `c_x[i] = x[i] - mean(x[R])` for i in R, missing
elsewhere. The mean and the difference are computed in double precision and stored as `float`.

## Evidence

| Point | Status | Source |
|---|---|---|
| Prints nothing | witnessed | G1UYL0 evaluation, evaluation_aut, structural logs (Dataverse files 4641917, 4641898, 4641899) |
| New names `c_<name>`, in varlist order after wildcard expansion | witnessed (names); order inferred | same logs: later lines read the `c_` names of a plain variable and of a wildcard list |
| Storage `float` | inferred | authors who wanted double wrote the package's `double` option (Dataverse file 4877006, four echoes) |
| Mean on each variable's own rows vs rows where all are present | unwitnessed | refused when the listed variables' missing rows differ; equal rows give one answer |
| Variable label of the new variables | unwitnessed | the label refuses where read: `local : variable label`, `describe`, labelled tables, `save` |

Census: 9 of 3,332 Dataverse logs echo `center` 19 times (11-26). The 4 plain echoes are all
G1UYL0; the other 15 use options (`standardize`, `inplace`, `gen()`, `pre()`, `double`,
`nolabel`), weights or `if`, and those refuse.

## Refusals

Options, weights, `if`/`in`, abbreviated names, string variables, a repeated variable, a new name
over 32 characters, an existing `c_` target, and differing missing rows across the varlist.

## Independent check

The arithmetic is a mean and a subtraction; the unit tests pin the float-rounded values against
NumPy directly. The open-set check is the G1UYL0 replay: the authors' `gen` lines after `center`
report missing-value counts that follow from the new variables.
