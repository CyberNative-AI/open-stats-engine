# `asdoc logit` and `asdoc xtreg`

`asdoc logit outcome exposure, nolog tzok save("trial results.doc")` runs the
same model as `logit`, and `asdoc xtreg outcome l.exposure, robust nested dec(3)`
the same model as `xtreg`. The transcript shows the usual model output followed by
the document name. The default destination is `Myfile.doc` in the current
working directory. `save()` can select another file within that directory.

The document uses RTF with each fitted model printed in a monospaced font.
The `nested`, `dec()`, `setstars()`, `fs()`, `font()`, `stat()`, `reset`,
`title()` and `keep()` options are accepted for script compatibility. This export
uses the engine's table layout and formatting. Each model occupies a separate block;
the nested Word table of the original writer is not reproduced, so the document
bytes are not a claim about that writer. `tzok` adds its line to the transcript.
Model options such as `cluster()`, `nolog` and `robust` are passed to the model
command, which accepts or refuses them as it would unwrapped.

A new document starts with the current model. The engine appends subsequent
successful fits to documents it wrote. `replace` starts a new document at the
same path. Use a distinct destination for each concurrent run.

## The existing-file notice

When the document already exists, the transcript shows
`(File Myfile.doc already exists, option append was assumed)` before the model
output, unless the options contain an `append` or `replace` separated from the
option before it by whitespace. The rule is read from echo spacing in two open
logs (134 blocks): `reset` blocks print it, `… stat(ll chi2 p) append` blocks do not,
and the three HWMZII blocks ending `keep(…)append`, with no space, print it and
still add the model to the document. Those logs cannot tell this rule apart from
an `xtreg`-specific one or one tied to `keep()` as the last option, so an `append`
or `replace` written directly after any other option, or after `keep()` under
`logit`, is refused.

## `asdoc xtreg`

Before the model output, `asdoc xtreg` prints `(N missing values generated)`,
where N is the number of observations whose declared panel variable is missing,
counted over the whole dataset. The open HWMZII log prints 10 in all 12 blocks,
with and without an `if` restriction, and the panel variable is the only variable
in that dataset with 10 missing values. With no missing panel values the line is
not printed, as for `generate`. This is an inference from one log.

Other model commands and the original table writer's document format are
outside this implementation. Model restrictions are listed in [logit](logit.md)
and [xtreg](xtreg.md).
