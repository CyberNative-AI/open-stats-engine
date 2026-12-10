# eststo

Source of the behaviour: the authors' published logs of three open-list packages, retrieved
2026-11-24 and 2026-11-25: 7MYOFM (doi:10.7910/DVN/7MYOFM), LJXGBB (doi:10.7910/DVN/LJXGBB) and
5T2U2K (doi:10.7910/DVN/5T2U2K, `Replication_Appendix.log`). The package's source code was not read.
`eststo` is a community add-on, not a vendor command.

## What the logs show, and what is built

| Form | Output in the logs | Built |
|---|---|---|
| `eststo clear` | nothing | yes |
| `eststo: [quietly\|qui] <estimator>` | the estimator's own output (none when quiet), then `(estN stored)` | yes |
| `eststo name: <estimator>` | the estimator's own output, no stored line | yes, prints nothing of its own |
| `eststo [name], title("text"): <estimator>` | unnamed stores print `(estN stored)` (3ZVRIQ, log 6152077, lines 30–40) | yes, saves the title with the stored model for `estout` |
| `eststo` after an estimation | not in these logs | yes, same message as the prefix form |
| `eststo name` after an estimation | nothing (672 echoes in 53 census logs, none followed by output) | yes, stores the active estimates as `name`; options after a comma `Unsupported`; a name `eststo` already holds is replaced (below) |
| `eststo name: <estimator>` when `eststo` already holds `name` | the new fit, no error, no stored line (YVFD9A, below) | yes, replaces the stored model silently |
| `eststo drop ...`, prefix options other than `title()` | outside the supported forms | `Unsupported` |

Facts read from the logs:

- The `(estN stored)` line prints even when the estimator ran under `quietly`; the prefix only
  silences the command after the colon.
- After a loud estimator the line follows the last line of its table with no blank line between.
  A blank line follows the stored line, as after any command that printed.
- N counts 1, 2, 3 ... within one run of stores and restarts at 1 after `eststo clear`: in the
  62 runs of stores (each starts at the log start or after a clear) across the three logs, the messages are `est1`, `est2`, ...
  in order, every time (run lengths 1 to 7).

## Decisions

- Numbering is the number of models `eststo` still holds, plus one. No log shows a drop or a mix
  of named and numbered stores, so this is the simplest rule the logs allow. If that name is
  already taken by `estimates store est3`, the engine stops with `Unsupported`.
- `eststo clear` removes only the models `eststo` stored. Models stored with `estimates store` stay.
  Not witnessed either way; chosen so a hand-stored model is never lost silently.
- Storage is `estimates store NAME`, the same code path as a hand-stored model, so `esttab` reads
  both alike (unit test: identical CSV bytes). The saved copy carries the title for `estout`.
- The estimator after the colon runs first. If it stops (error or `Unsupported`) nothing is stored.
  A command that leaves the estimation results untouched (`eststo: summarize x`) is `Unsupported`.

- Replacing a name. YVFD9A (doi:10.7910/DVN/YVFD9A, do-file 6385733 lines 112–123
  and 167–170, log 6385734 from line 782) stores `m1a` and `m1b` for one table, stores them again with
  other models for the next table with nothing cleared in between, and reads them by name in `esttab`.
  The log prints the new fit and no error. The public `eststo` help
  (http://repec.org/bocode/e/estout/hlp_eststo.html, read 2026-11-27) says a named set of the same name
  is always overwritten, with no option. Built: the stored model is replaced and keeps its name.
- Where a replaced name then sits in `eststo`'s own list is not shown by any log, and `esttab` or
  `estout` given no model names read that list in order. After a replacement that read is
  `Unsupported` until `eststo clear`; commands that name their models are unaffected.
- A name stored only by `estimates store` is not `eststo`'s; replacing it with `eststo` stays
  `Unsupported` (no log shows it).

## Not built

`eststo drop`, options without a prefix command, several names before the colon, and
estimators the engine does not support.

## Correction, 2026-11-26

The named form first printed `(name stored)`, inferred from the unnamed form. The wider set of public
logs says otherwise: none of 1,538 named prefixes prints a stored line (75 before `margins`, 1,463
before other commands), while 2,911 of 3,069 unnamed prefixes print `(estN stored)`. A named store
now prints nothing of its own.
