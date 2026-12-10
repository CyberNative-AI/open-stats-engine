# Matching rules

Current version: **2026-11-24.46+45+42**. Two implementations follow this text: the open harness
(`harness/logmatch.py` with `harness/doread.py`, labelled .46+45+42: they implement this text except `.29`, `.30` and `.33`; see the change log; `.39` and `.45` are in this text under their held numbers; `.40` (section 9, SMCL-derived logs in the held-out scorer) is written on a branch and is not in this text yet; `.42` is in this text under its held number) and an independent held-out scorer, written and run by people who write
no engine code. A held-out score is labelled with the rules version its scorer implements.
Neither imports the other. A change after a scoring run needs a dated entry in the change log at the end, and a
new version; old scores keep their label.

The scored record is the engine's **transcript**, the file `python -m ose run FILE.do --transcript OUT` writes.

## 1. Denominator

- **Expected log = the authors' log.** The denominator is the commands in it. The engine cannot change it.
- A **command** is a top-level logged command block: a line starting `. `, plus its `> ` continuation lines, plus the output up to the next `. ` line.
- A loop or program call is **one** command. Its body lines (`  2.   cmd`, `  3.`) are part of its output and are compared with it. A 100-iteration loop counts once. This is stated so nobody reads the number as "executed lines".
- **Not counted:** blank commands, comments the echo proves are comments (below), `log using/close/on/off` lines the scorer reads (with or without `capture`, `quietly` or `noisily` prefixes, .11), `set more off`-style session settings (an explicit list in the tool, versioned) the scorer reads, `#delimit` directives on a line of their own, and the header and footer blocks of the log. "Reads" is defined in the next point. A `log` line or a setting whose echo the scorer does not read (for example `log close;`, which holds a `;`, when the do-file cannot be read either) is counted like any unread echo: it is in the denominator, never in the numerator, and it is `NOT_RUN` when the engine's transcript has no echo to align with it.
- **The scorer reads an echo only when every reading agrees (.13, narrowed in .14).** A command's echo is its `. ` line and its `> `
  lines. The log prints `> ` both before a new line of a continued command and before the rest of a long line
  wrapped at the line width, and the log does not say which. Nor does it always show the delimiter mode: a log can be
  opened after a `#delimit ;`. So the scorer does not work out where the do-file's lines ended or which mode was in
  force. It takes the echo's text with its `> ` lines appended, and reads it only in the cases below, which give the
  same answer under every reading (either mode, each `> ` a wrap or a new line). The kind of an echo is decided from
  its own text, and nothing from the line width. The one look past the echo is the last-statement point below, which
  reads the records after it in the same session and can only make an echo unread.
  - *Comment, not counted.* (a) The text starts with `*` (not `*/`) and holds no `/*`, `*/`, `///`, and no `;`
    except as its last character. (b) A one-line echo that starts with `//` (including `///`) and holds no `/*`,
    `*/`, and no `;` except as its last character: a continued line would have been echoed with `> `. (c) The
    text starts with `/*`, ends with `*/`, and holds exactly one `/*`, one `*/`, no `//` and no `;`.
  - *Directive, not counted.* A one-line echo that is exactly `#delimit ;` or `#delimit cr` (any abbreviation down
    to `#d`), or the glued form (.42): `#delimit;` or `# delimit;`, optionally followed by `clear;`
    (`# delimit;` with `clear;` on the same line), the full word `delimit`, no blank before the `;`. No other glued form is a directive: an
    abbreviation (`#d;`, `#delim;`) or any other trailing text (`# delimit;count;`) is an ordinary command, counted as
    before. A set-aside directive never adds a row, whichever side prints more. The do-file reader reads the lines after a glued directive in
    `;` mode, as it does after `#delimit ;`. **Leftover directive output (.42, reported, not scored).** For every
    directive block that is set aside, glued or canonical, take the output of the authors' block and of the engine's
    aligned block, drop the first `delimiter now ;` or `delimiter now cr` line, trim blank lines at the start and the end,
    and compare what is left as in section 2. When the two differ, the case records one entry
    `{line, cmd, expected, got}` (the first differing pair) under `directive_residual` in `results.json`, and the
    summary counts the cases with an entry as `directive_residual_cases`. The entry is not a row: it changes no
    numerator, denominator, headline, strict figure or class count, and `directive_residual_cases` is in no ratio.
    A block aligned to the engine's stop is not looked at.
  - *Plain, counted, can earn credit.* (a) The text holds no `//`, `/*`, `*/` and no `;` at all, does not start
    with `*` or `#`, and has at most 8 log lines. A closing `;` is part of the command in CR mode and ends it in `;`
    mode, so an echo with a `;` is not read (.14). With no `;` the echo was not in `;` mode, because a statement
    without its `;` runs into the next do-file line, which is echoed with `> ` in the same echo. So each `> ` is a
    wrap, and the command is the text with its `> ` lines appended, nothing added. As a guard that can only withhold
    credit (a log whose wrap lines lost their trailing blanks), every way of joining the lines with or without a
    blank must give the same kind of command: the not-counted lists, the volatile lists (section 6), a `log` line
    and the `save` condition in 8.1.
    (b) A one-line echo with no `"`, `` ` `` or `;` whose only comment is one `/* */` that ends the line. The command
    is the text before it. (c) A one-line echo with no `"`, `` ` ``, `;`, `/*` or `*/`, whose only `//` (or `///`)
    follows a blank. The command is the text before it.
  - *The last statement of a do-file is not read (.14, .17).* The argument in (a) needs a next do-file line, and
    the scorer looks for it only in the log records that follow the echo in the same recorded session. An echo that
    would be plain is not read when those records show no next statement for it: an `end of do-file` line in its
    output or in the output of the empty prompts after it, no echo after it other than empty prompts, a `#delimit`
    directive as the next echo, or a log header or footer block before the next echo (.17). A log file can hold
    more than one session (closed and opened again with `append`); the first echo of the next session says nothing
    about the previous do-file. The log cannot show whether an unclosed `;`-mode statement ran there. `log` lines
    and the not-counted settings stay not counted.
  - *Read from the do-file (.15).* An echo that the points above leave unread, including one left unread only
    because it may be the last statement of a do-file, is read from the case's do-file when all of these hold.
    The do-file is the authored file the case pins by sha256; it is part of every case.
    (a) *Place.* Compare do-file lines and echo lines with every blank and tab removed. A place is a run of
    consecutive do-file lines that the echo's lines give in order, each do-file line by one or more consecutive
    echo lines (a wrap); a do-file line is complete at the first echo line after which the texts are equal. Every
    place in the do-file is found.
    (b) *One unit at top level, in a known mode.* The do-file is read from its first line in CR mode, honouring
    `#delimit` (a directive on a line of its own), `///`, nested `/* */`, `//` after a blank or at the start of a
    line, a `*` comment line in CR mode (continued by `///`), and a `*` comment statement in `;` mode (to its
    `;`). The place starts where a statement or comment starts and ends where one ends, at line ends, and holds
    exactly one statement, one directive, or only comments. It is outside every `{ }` block body and every
    `program`, `mata` or `python` body up to its `end`; the line that opens a block is outside it. The mode is
    *unknown* from these points on, and a place in unknown mode is not read: once a `#delimit ;` has been seen,
    after any `do`, `run` or `include` statement; after a `#d…` statement not on a line of its own; after a `"`
    string left open at a line end; after a `}` with no open block; after a `*` comment line in which the `/*` and
    `*/` pairs, nested and counted from its first `/*`, leave a comment open at the line end (.25). Otherwise the
    text of a `*` comment line, a `/*` in it included, is comment to the line end. A statement left unfinished at the end of the
    do-file (no `;` in `;` mode, a `///`, an open comment) is not read.
    (c) *One reading.* The do-file is read twice, once treating `"…"` and `` `"…"' `` as strings (a `//` or `/*`
    inside is text) and once not. Every place must give the same lines (trailing blanks removed, and leading
    blanks on the first line), and both readings at every place the same unit, mode and command. Otherwise the
    echo stays unread.
    (d) *Order.* The do-file is read for a case only when every counted echo that the points above read as plain
    (so not `log` lines and not the not-counted settings, which authors often type at the prompt) has a place,
    each place after the one before. If one does not, nothing in that case is read from the do-file. This guards
    the premise below: a do-file edited after its log can put a statement in a different mode with every line
    still matching.
    *A leading preamble (.37).* Before the first counted plain echo of the case's log that has a place, a run of
    counted plain echoes without a place is allowed: commands run before the do-file in the same session (a `use` or
    `cd` through a macro the do-file never defines is the open example). Every such echo must be one line (no `> `
    continuation), and no `#delimit` line may appear in the log before the first placed echo; otherwise (d) fails as
    before. From the first placed echo on, (d) is unchanged: every counted plain echo has a place, each after the one
    before, so an unplaced echo after it still voids the read for the whole case. Preamble echoes are scored as the
    log reads them; nothing about them is read from the do-file, and they gain no credit from this rule. This is not
    a list of shapes: any single-line plain echo qualifies, so no command name is special-cased.
    *Multi-line echoes are in the walk (.39).* The walk covers every counted echo the points before read, plain or
    multi-line, in log order. A multi-line echo that has places in the do-file must have one after the place of the
    echo before it, and the walk continues from the earliest such place; if all its places lie at or before the
    previous one, (d) fails for the case. A multi-line echo with no place anywhere stays unread for its own row and
    does not void the read for the case (requiring every unread echo to be placed would cost 362 open rows and is not
    taken). A repeated statement text is not required to have one place (requiring a unique
    place would cost 149 open rows and is not taken); the walk takes the first place after the previous one. A
    one-line echo the points before leave unread stays outside the walk.
    The preamble ends at the first echo, plain or multi-line, that has a place: with no placed plain echo, a placed
    multi-line echo ends it.
    The command is the statement with its comments replaced by a blank and its lines joined with a blank, and
    the echo is classed from it as a plain echo is: comment or directive (not counted), `log` line, not-counted
    setting, volatile, or counted and creditable (8.1 applies). The engine's echo is read the same way from the
    same do-file. *Premise, stated:* the case's do-file is the file whose run the log records; every case assumes
    it, and (d) checks what the log can show of it.
  - *Output belongs to the echo before it in the same session (.19).* Lines after a header or footer block and
    before the next session's first echo (a log opened inside a loop prints output before its first top-level echo)
    belong to no block, as lines before a log's first echo do. They never join the previous session's last block.
  - *Anything else is not read.* It is counted (never left out, never excluded as volatile), its output is compared
    without the 8.1 join, and it earns no credit of any kind: matching output is class `AMBIGUOUS`, with no headline,
    strict or unwitnessed credit, and it never witnesses a silent block. Output that differs is still `WRONG`.
  - *A row earns credit only when the expected and the actual echo are both plain.* If either is not, the row
    follows the previous point. When either echo was read from the do-file (.15), the two commands must also be
    equal; if they are not, the row follows the previous point. Whether a row is counted is read from the expected
    echo.
  - Alignment and the evidence keep the echo as printed.
  - *What "the same command" means here (.17).* The rules before .15 read the echo **as the log displays it**;
    .15 reads the do-file only for an echo they leave unread. Two plain echoes are the same command when their
    displayed text is equal after the normalization in section 2 (runs of blanks read as one blank, absolute paths
    read as their file name). The display can lose information: a tab is shown as blanks, and blanks inside a
    quoted string are merged by the normalization. Two commands that differ only there, for example
    `local s "a<tab>b"` and `local s "a b"`, compare as the same command. So a credited row says: the displayed
    command agrees and its output agrees; for a silent command, the displayed command agrees and the witness in
    section 2 holds. It does not say that the two programs ran byte-identical command text or stored the same
    values. The engine and the authors run the same do-file, so this is a difference the scorer cannot see, not
    one it allows.
  - *What this costs.* A command continued with `///`, a command with a comment in the middle, a wrapped `//`
    comment, every echo with two statements, every echo with a `;` (so every statement of a log in `;` mode) and the
    last statement of a do-file are counted and not credited, even when their output matches. The
    `AMBIGUOUS` count is reported beside the score, so the work they hold stays visible. Reading them needs
    evidence the log does not carry, such as the do-file's own line breaks, which .15 reads where (a)-(d) hold.
- **Excluded and reported separately (volatile):** commands whose output is defined by the clock, the machine or the RNG, listed in section 6. They leave both numerator and denominator and appear as "excluded: volatile" per package, so excluding cannot hide a failure.
- Per-case denominator is fixed when the case is sealed, from the log alone, before any engine run.

## 2. Matching one command block

A block matches when **its command text aligns and its output matches**.

- **Alignment.** Command texts are compared after collapsing whitespace and normalising absolute paths to their basename (the authors' machine paths cannot appear in our run). Blocks are aligned in order (longest common subsequence on command text). An unaligned expected block is `NOT_RUN`.
  - **Blank echoes take no part (.43).** A blank echo (an empty prompt, `. ` with nothing after it) is not counted (section 1), and on either side it is left out before the subsequence is taken: it never pairs with anything, and blank echoes, the transcript's closing empty prompt among them, never decide which counted block pairs with which. Reason: logs and transcripts print different numbers of empty prompts (a blank do-file line, the prompt after a do-file's last statement), and a longest common subsequence that counts them can pair the transcript's closing `. ` with one of the log's blank echoes before the last counted block and leave that block unaligned, so it scored `NOT_RUN` although the engine printed it. Comment and directive echoes still take part: their text is content. A transcript that really stops before a block still leaves that block unaligned. A stop whose record ends a blank last block is unaligned too, and falls where section 3 (`.28`) places an unaligned stop.
- **Output, headline ("token match").** Each output line is split on whitespace. Same token count per line, same number of lines, then token by token:
  - Non-numeric tokens: exact.
  - **Integers (no decimal point, no exponent): exact.** Observation counts, degrees of freedom, group sizes, years. Rule `.1` allowed ±1 on these, so `1000` matches `1001`. That passes a wrong N. Not allowed here.
  - Decimals: the actual token must be within **1 unit of the last printed digit of the expected token** (an expected `0.1234` accepts `0.1233`–`0.1235`) and must print the same number of decimals. Thousands separators ignored. Exponent forms compared by value.
  - **Numbers inside a token** (`(2,317`, `obs)`, `(0.1234)`, `[1.23e-05]`) follow the same three rules. The
    characters around them, signs included, must be identical, and a token must hold the same count of numbers on
    both sides. So `(2317` matches `(2,317`, and `(0.1234)` matches `(0.1235)` as `APPROX`.
  - A decimal that differs by exactly one unit is counted as `APPROX` and reported. A rate of `APPROX` above 5% of matched numeric tokens in a case is a flag for review, not a failure.
- **Output, strict ("layout match").** Same, with exact spacing after right-trimming. Reported beside the headline, not part of it. It catches table layout bugs the token rule cannot see.
- **Wrapped output lines (.28).** Stata wraps an output line that is longer than the line width and marks the rest of it with `> `. A `> ` line after the block's first output line is the rest of the output line before it: it is joined to that line with nothing added, on both sides, before any comparison (the engine does not wrap its output). One exception, **a title word broken by a narrow console (.45, headline and strict).** When the last token of the text before the break and the first token after it (blanks around the join ignored) are each outside the fixed title vocabulary, and their concatenation is inside it, the blanks at the join are dropped, so the word is one token. Vocabulary, exactly: `Coef.` `Std.` `Err.` `Conf.` `Interval]` `[95%` `P>|t|` `P>|z|` `Coefficient` `std.` `err.` `conf.` `interval]`. Reason: the piece before the break is padded with blanks to the console width, so `[95% Con` + 54 blanks + `f. Interval]` reads as `Con f.`, two tokens. It removes blanks only, never a character that is not a blank; a break between two whole vocabulary words, or inside any other word, is joined as before. `[95%` is one fixed spelling: another confidence level needs a new dated entry with a witness. A break inside `[95%` (`[9` + `5%`) turns the tokens `9` and `5` into `95`, the number Stata printed. Output lines only, never the lines of an echo. Not covered: a wrap inside a `lincom` or `test` constraint line, which loses the blank Stata dropped at the break. A `> ` line directly under the echo, before any output, belongs to the command (section 1).
- **Empty expected output** (`generate`, `replace`, `drop`, ...): matches if the command ran without an engine error **and the witness rule holds.**

### Witness rule (guards against silent no-ops)

A command with no output can be passed by an engine that does nothing. So: a silent command is credited only if the **next counted output-bearing block in the same recorded session of the authors' log** matches (.18). A session ends at a log header or footer block (section 1, last-statement point), so output from another session never witnesses it. The log does not always show where one do-file ends inside a session (a `do` call runs another file in the same session), so the search is per session, not per do-file. A silent command with no later output-bearing block in its session is credited if the engine ended without a stop and **that session** has at least one matching output-bearing block. The primary score uses this rule. The unwitnessed number (every silent command that ran without error is credited) is reported beside it, because the project's headline definition is "executes with output that matches".

## 3. Failure classes (each failed block gets exactly one)

| Class | Meaning |
|---|---|
| `AMBIGUOUS` | The output matches, but the scorer does not read the echo of this command, on either side (section 1, .13). No credit of any kind. |
| `UNSUPPORTED` | The engine said it does not support the command or option. Correct behaviour; scores no credit. |
| `NOT_RUN` | No aligned block in the actual transcript. Includes every block after the engine stopped. |
| `WRONG` | The engine ran the command with no error and printed output that does not match. These are the **known wrong results** the release rule counts. |
| `ERROR` | The engine raised an error the authors' log does not show. |
| `CRASH`/`TIMEOUT` | Engine process died or hit the time cap. Blocks after it are `NOT_RUN`. |

After the engine's first `UNSUPPORTED`, `ERROR` or `CRASH` in a do-file, **every later block of that do-file is `NOT_RUN`**, even if the engine continues. Continuing past an error means state is a guess. The one exception is the failing block itself: when the authors' log shows the same error at the same command, that block is compared instead of being marked `ERROR`, under the conditions below. The blocks after it are `NOT_RUN` all the same.

Whether the engine stopped is decided by its process status, and where it stopped is read from the transcript (.21). The engine's command line writes a stop line (`** ose: error|unsupported|crash: …`) as the transcript's last line exactly when it exits 1, 2 or 3, and never when it exits 0.

- **Exit 0:** the run ended cleanly. A last line that looks like a stop line is ordinary output, compared like any other.
- **Exit 1, 2 or 3:** the run stopped, as `ERROR`, `UNSUPPORTED` or `CRASH`. If the transcript's last non-blank line is a stop line, that line is the engine's record and is not compared (.23: the record is found by this position, never by its text; a line with the same text anywhere else is ordinary output and is compared). An `end of do-file` line directly before the record, in the same block, is the engine's footer and goes with it. The record names the failing command by where it sits: at the end of the last block's output, that block takes the stop; after a new log header, where section 1 assigns output to no block (a command that opened a log and then failed before the next echo), the last block takes the stop whatever its output before the header shows. With no stop line, the last block takes the stop all the same.
- **Any other status, or a timeout:** a process killed by a signal (a negative status), a status outside 0 to 3, or a run stopped by the time cap wrote no stop line. The run stopped as `CRASH`, the last block takes it, and no line is taken out. A timeout has no process status; the harness tells the scorer the run timed out and never stands in an exit code for it (.23).
- **No status:** when a transcript is scored without its process status, a stop-shaped last line is read as a stop, and the run is never taken to have ended cleanly. A transcript alone cannot separate a displayed string from a real stop, or a finished run from a killed one, so both readings can only withhold credit.

**Where an unaligned stop falls (.28; no-follow case stated in .29).** The block that takes the stop is the engine's last block. When no expected block is aligned with it (the authors' log never shows that command: the engine's own first command, a `ssc install` the authors ran in another session), the stop falls on the first counted expected block after the last counted expected block aligned to an engine block (the first counted block when none is). Counted expected blocks before that one, which no engine block aligns with, stay `NOT_RUN`; an expected block aligned with an engine block is never taken from it by the stop. A blank or comment echo that equals one of the engine's is not counted and marks nothing. **If no counted expected block follows the last aligned one, the stop marks no row.** Reason: every counted row of the authors' log is already aligned, so the failing command has no row of its own, and putting the stop on an aligned row would turn a block that matched into an `ERROR`. The stop is still a stop: the run record keeps the exit status and the first-stop kind (those counts are read from the record, not from rows), no row gets `ERROR`/`UNSUPPORTED`/`CRASH`, and the session-end fallback of section 2 credits nothing, because it needs a clean end. A row's class comes from alignment alone, so rows that matched stay `MATCH`.

A block that takes an `UNSUPPORTED` or `CRASH` stop is never `MATCH`, whatever its output: a log made by Stata can show the same Stata error at the same command, but it never shows the engine's own unsupported or crash stop (.23).

A block that takes an `ERROR` stop is compared with the authors' block only when the stop record ends that block's own output. A stop held after a new log header stays `ERROR`. When it is compared, the rest of section 3 and section 1 still apply (.24):

- different output is `ERROR`;
- equal output is `MATCH` only when both echoes are read (section 1). If either echo is unread, equal output is `AMBIGUOUS`, which earns no credit.

The engine's failing command is the last statement in its transcript, and section 1 does not read a last statement from the log alone. When the harness passes the case's do-file, .15 can read that echo from the do-file. Equal error output is then `MATCH` and earns credit; without the do-file it is `AMBIGUOUS`. In either case it is counted, and it is never `ERROR`.

A run that stopped did not end cleanly, so the session-end fallback in section 2 credits nothing; it also credits nothing when there is no status.

## 4. What is reported

For every run: `rules` version, engine commit, set (`open` or `heldout`) and generation.

- Numerator and denominator in commands, packages and cases. Headline = witnessed matched commands / counted commands, pooled over cases (micro).
- Package-weighted mean (macro) beside it, and a package-level bootstrap interval (2,000 resamples, seed fixed in the rules) on the headline. Held-out sets of 30–100 packages need an interval to mean anything.
- Cases and packages that run end to end (all counted blocks match).
- Counts per failure class and the count of `WRONG` blocks.
- Strict layout score, unwitnessed score, `APPROX` count.
- Excluded-volatile counts.
- The largest package's share of the denominator.

## 5. Unsupported commands the engine must refuse

`shell`, `!`, `winexec`, `xshell`, and any command that runs another program must be refused with `UNSUPPORTED` and an engine error. The inputs are strangers' do-files; the engine is not allowed to run anything they name. Scored as `UNSUPPORTED`, not penalised beyond that.

## 6. Volatile output (excluded, counted, listed per package)

- **Clock and machine:** commands that print dates, times, elapsed time, memory, host or user names, working directory or paths (`display c(current_date)`, `$S_DATE`, `timer list`, `creturn list` fields on those, `pwd`, `query`-style dumps). Detected by a fixed, versioned pattern list in the scorer.
- **Random numbers.** The engine cannot be expected to reproduce another program's generator. Therefore:
  - Commands that consume the RNG are excluded: `runiform()`, `rnormal()`, `rbinomial()` and the other `r*()` functions, `set seed` followed by `bootstrap`, `bsample`, `simulate`, `sample`, `splitsample`, `permute`, and `jackknife` with random subsetting, and the resampling multiple-testing programs `rwolf`, `rwolf2` and `wyoung` (.32).
  - Later commands count normally. If they mismatch because the data came from the RNG, they are `WRONG` or `NOT_RUN`. That biases the score down and is the conservative direction.
  - Each package is flagged `rng=yes/no`. A **no-RNG score** (packages with `rng=no` only) is reported beside the headline, so readers can see how much RNG use costs.
- Version-dependent text (banner, `version` line, deprecation notices) is ignored.
- **Directory after `cd` under a declared path map (.16).** A run declares a map when the user passes
  `--path-map` before the run: an open case through its `path_maps`, a held-out package through a map derived
  from its README before the run. A run under `ose run --author-paths resolve` (decisions §23) also declares a map.
  Without a declared map nothing in this point applies. Under a declared map, the
  output of a block whose command is `cd` or `chdir` is set aside when all of these hold:
  - the command is `cd` or `chdir` with at most one prefix, `capture` (down to `cap`), `quietly` (down to
    `qui`) or `noisily` (down to `n`), the command read as section 1 reads it;
  - the expected block and the aligned actual block each have exactly one non-blank output line. A block with any
    other output, on either side, stays compared and can score `WRONG`;
  - the engine did not stop on that block (a stop is classed as section 3 says).

  The echo still counts and is still aligned and compared (sections 1 and 3). The block is then treated as a silent
  block for the witness rule: it witnesses no earlier block. It earns **no** headline credit, because nothing is
  witnessed on either side; it earns unwitnessed credit when its echo matches, like any silent block. So a case with
  such a block is never fully matched in the headline. `pwd` is not part of this point: the clock and machine list
  already excludes it whole, with or without a map. Reported as `map_output_set_aside`.
- **A machine directory as the last output line (.31).** A program that changes into a scratch folder and back
  prints the working directory, as `cd` does, after its output. The authors' line is a path on their machine; the
  engine's line is the directory the run started in. This needs no declared map and no command name. When the plain
  comparison of a block fails, the block is compared again without its last non-blank output line on each side if all
  of these hold:
  - the expected line has the shape of an absolute directory path: a drive letter, a colon and `\` or `/`; or a
    leading `\\`; or a leading `/`; each followed by a non-blank character, and trimmed of blanks at both ends;
  - the actual line, trimmed, equals the working directory the run was started in (`--cwd`, absolute, as the engine
    reads it). A run that does not say its directory sets nothing aside;
  - each side keeps at least one other non-blank line. A block whose whole output is that line is not covered (`cd`
    under a map has its own point above; `pwd` is excluded whole);
  - the engine did not stop on that block.

  What is left is compared as section 2 says: same number of lines, every other line and number as before, blank
  lines included. The block keeps its output, so it witnesses earlier silent blocks and earns headline credit when
  the rest matches. It never earns strict (layout) credit, because that line differs. A block that matches without
  the rule is not touched. Reported as `dir_line_set_aside`.
- **Command timing line (.29).** With `set rmsg on`, Stata ends each command's output with one line `r; t=<seconds> <clock time>`. An invented example is `r; t=12.34 7:08:46`. It is clock output, like `c(current_time)`: it is set aside on both sides before the lines of a block are compared. Exact shape, after trimming blanks at both ends: `r; t=` + digits + `.` + 2 or 3 digits + one blank. The clock time has one or two hour digits, two minute digits and two second digits, separated by colons. (Seconds with 3 decimals are older-release output, seen in 5 census lines.)
  - **Where.** Only the run of such lines at the end of a block's output; blank lines between the lines of the run do not end it. `if cond cmd` runs `cmd` inside the `if`, so its block ends with two such lines (23 blocks in one census log). A line of this shape earlier in a block's output is output and is compared. Lines after a log header and before the next echo belong to no block (section 1, .19), so the first timing line of a session, printed before any echo, is not seen at all.
  - **Whether the do-file turned `rmsg` on is not asked.** The authors' session may have had it on from an earlier do-file: in the open log where this was found, the first timing line is about 1,360 lines before the do-file's own `set rmsg on`. The rule reads the log only.
  - **Effect on a block.** A command whose only output was the timing line is silent, so it needs a witness (section 2). The command still counts: `set rmsg` itself stays in the not-counted list, the commands that follow it do not leave the denominator.
  - **Engine side.** The engine prints no timing line. If it ever does, the same rule sets it aside, so printing one earns nothing.
  - **Witnesses.** Rmsg on: VFVUVT `03_robustness_clean` (233 timing lines, `clear all` has the timing line as its only output). Rmsg off: the other 43 open cases, whose logs have none. A block of either log scores `MATCH` against an engine that prints no timing line. Tests: `tests/test_rules29.py`.
  - **Not covered.** A `display` whose last output is a literal line of this shape is set aside too, with no way to tell it from the timing line, and it was not checked whether any census log has one. A log that prints the timing line in another layout (a localized decimal mark, say) keeps it and scores `WRONG` with the numbers equal.
- **Converged solver trace before a table (.44, headline and strict, expected side only).** `teffects ipw`, `teffects aipw` and `mediate` print a solver trace before their table: one line per iteration, `Iteration k:   EE criterion =  x`, then one blank line. An invented example is `Iteration 0:   EE criterion =  2.114e-14` followed by `Iteration 1:   EE criterion =  3.871e-27`. When the solver has converged, x is an estimating-equation residual at machine precision: no method predicts its digits, and a second program that solves the same equations prints other digits. The engine prints no trace. Under section 2 (same number of lines) such a block would score `WRONG` with every number in the table equal.
  - **Shape.** A trace line, trimmed of blanks at both ends, is `Iteration` + one blank + digits + `:` + blanks + `EE criterion` + optional blanks + `=` + optional blanks + one token. The run is lines of this shape numbered 0, 1, 2, ... with no gap and nothing between them.
  - **What is optional.** In the expected block's output, after the blank lines at its start, a run of trace lines in which every x reads as a number from 0 to 1e-10, followed by exactly one blank line and then a non-blank line. The run and that one blank line are dropped from the expected output, in the output 8.1 joins and in the unjoined output, when the aligned actual block has no line of the trace shape anywhere in its output. What is left is compared as section 2 says; the table is compared as before.
  - **Stays compared.** A trace the engine prints: one trace-shaped line anywhere in the actual block turns this point off for that block, so printing a trace can only lose. A run with any value above 1e-10, a value that does not read as a number (or reads as negative), a run that does not start at `Iteration 0` or skips a number, a run with no blank line or with two blank lines after it, a run after other output of the block, and a block whose whole output is the trace. A non-converged trace is evidence about the fit and is never set aside. Other solver traces (`GMM criterion`, log likelihood, plain `criterion`) are output.
  - **Effect on a block.** The block keeps its table, so it keeps its output, witnesses earlier silent blocks, and earns headline and strict credit when the rest matches. Reported per row as `ee_trace_set_aside` and summed in the summary.
  - **Witnesses and counts (census counts only; lines read only in the open log).** All 3,332 census logs: 72 trace lines in 36 runs in 5 logs of 5 packages; every run is 2 lines, starts at `Iteration 0`, is the block's first output after the echo's blank line, and is followed by exactly one blank line; 24 runs follow a `mediate` echo and 12 a `teffects` echo; 0 values above 1e-10. The largest is 2.733e-11; 4 lines lie between 1e-11 and 1e-10, all at `Iteration 0` (the starting values already nearly solve the equations), and every last line of a run (`Iteration 1`) is at most 1.012e-17. With the trace: open case 5T2U2K, census log 7240177, six `teffects ipw|aipw` blocks (trace lines at census-log l.1416 to l.1571; the case rows at expected-log l.1373 to l.1517). Without it: the engine's transcript of the same blocks. Tests: `tests/unit/test_logmatch_rule44.py` (invented logs; the fixture is the same block with and without the trace).
  - **Not covered.** A converged trace in another layout (a localized decimal mark, a release that wraps the line) stays and scores `WRONG` with the numbers equal. The bound 1e-10 is a judgement, not a witnessed release tolerance: it sits above the census's largest value (2.733e-11) and far below any value a non-converged fit would print, but the census has no run with a value above 1e-10, so no non-converged trace has been seen.

## 7. Tolerance for the estimator era

When estimator output arrives, the numbers come from iterative optimisation. The rule stays the printed-digit rule: expected `0.1234` accepts `0.1233`–`0.1235`. No wider tolerance is added without a dated entry, a reason, and a count of how many blocks the change would flip on the **open** set.

**Omitted-row numerical zeros (.35, 2026-11-27).** Headline only. In a coefficient-table row whose coefficient token is exactly `0`, t token `0.00` and p token `1.000`, and whose SE, lower and upper bound are each `0` or an e-notation token below 1e-8 in absolute value, the SE and bound cells are set aside, but only when **both** the expected and the engine row have this shape and the same cell count. The row label, coefficient, t and p stay compared, and so do the echo and every other row. Strict layout still compares these cells and counts them as misses. The headline prints `numerical_zero_cells_set_aside`. Rows printed `(omitted)` or `(base)` are not covered. The threshold is fixed in this text and is not tuned. Reason: the cells are zero in exact arithmetic, and their residue depends on the linear-algebra library. Open-set count at adoption: 1 case, 4 blocks, 24 lines. Census: strict shape 8 logs, 198 lines. Held-out g1/g2: 0 (held-out side count).

## 8. Release wording and tempfile names (added in .3, 2026-11-25)

Reason: the open set shows the same block printed with different wording by different Stata releases (`# of obs.` vs `Number of obs`, `(note: variable ...)` vs `(variable ...)`) with every number equal, and tempfile names that differ by machine. The engine cannot know which release the author ran, and the do-file does not say (`version 11;` does not change display text).

**8.1 Tempfile names are machine paths.** In output lines, an absolute path whose last component is a Stata or engine tempfile name (`St<digits>.<digits>`, `S_<digits>.<digits>` (.22), `ST_<word>.tmp`, `ose<word>.tmp`, `__<word>.tmp`, where `<word>` is one or more letters, digits or underscores) becomes `<TEMPFILE>` on both sides. Applies to headline **and** strict layout, as the volatile rule does. Text around the path is still compared. Other absolute paths in output stay exact; if they cost real blocks, that is a new dated entry with a count. A tempfile path also sets where a long save note wraps. Only in the output of a `save` command (abbreviations `sa`, `sav`, after `capture`, `quietly` or `noisily`, and only a plain echo (section 1): `/* note */ save x`, or a `save` continued after `/// text`, is not read and its notes are compared as printed), and only the two notes that the open logs show for a tempfile save, are lines joined: `(file <path> not found)` and `file <path> saved` with or without ` as .dta format`, where `<path>` is a tempfile path. A line that starts one of them is joined with the next one or two lines indented exactly four spaces, with a single space, only when the joined text is exactly one complete note. Both lengths are tried and the longer complete note wins, so a note split before `saved` and again before `as .dta format` is one note. The join also applies (.36) in the output of a plain echo (section 1) whose first word, after any `capture`, `quietly` or `noisily`, names a program that the case's own do-file defines with `program define` and whose body holds a plain `save` command (as above; a line with `///`, `/*`, `*/` or `;` is not plain) and holds no `display` or `di` command in any prefix form (`noisily`, `quietly`, `capture`, an abbreviation, inside a string or not; a comment is not read). A name defined more than once counts only when every definition qualifies; a body with a block comment, `#delimit` or no closing `end` line never does. Not covered, so their notes stay as printed: a program from an ado file, a program that calls another program that saves, a program defined in another do-file, an unread echo; none occurs in the open set. Join mechanics, the two notes and the placeholder are those of a `save` command. Then the placeholder applies, on both sides (.6, narrowed in .7 and .8). Every other line stays as printed, including any output of any other command, even a line shaped like a save note.

**8.2 Wording table (headline only).** `harness/wording-table.tsv` (a snapshot of the table both scorers share) lists regex rewrites applied to every output line of both sides before the token comparison. Strict layout never uses it, so it still counts these lines as misses.
- An entry needs two open-list logs from different releases showing the same block with equal numbers (for an optional line: one log with it, one without). Entries come from the open list only, never from held-out misses.
- **Fixed-template lines (clarified in .4).** For a line that is a fixed template (only names and numbers vary, such as a coefficient-table title row), "the same block" means the same line template printed by the same Stata routine, even if the two logs ran different commands (`regress` in one, `reghdfe` in the other), provided the numeric tokens of the line are equal. The rest of the block is still compared exactly. An entry covers only the variant the open list witnesses.
- **Label-only entries (added in .12).** An entry may also rest on two open-list logs whose numbers differ, when all of these hold: it rewrites only a label of letters and spaces at the start of the line; everything after the label is left as printed and must match a lookahead that fixes the rest of the line's template; and the open harness test shows that changing any one number of a matched line still scores a miss. The numbers of such a line are the data's (a year range, a variable name), not the release's, so two packages can never print them equal.
- **Spacing-only entries (added in .45, 2026-12-06).** An entry whose regex matches whitespace only (every other part of the pattern sits inside a lookahead or lookbehind) and whose replacement is empty may rest on open-list logs whose numbers differ: at least two open-list packages printing each form, from the same routine. Such an entry can only join a token to the next one; it never changes a character that is not whitespace, so it cannot change a number or the order of numbers. The open harness test checks, as for every entry, that rewriting the sample and every digit-inserted variant leaves the sequence of numeric tokens unchanged, and also that the rewritten line equals the input with whitespace removed at the matched places only. Strict layout never uses the table, so it still counts these lines as misses. Entry `f-header-dof-pad`: the older `regress` header pads the F degrees of freedom (`F(  d1,  d2) =`), the newer prints `F(d1, d2) =`; 102 open `WRONG` rows, all numbers equal. The pattern is not anchored, so it also removes the blanks after `F(` on any line that ends in the same `F(d1, d2) = x` tuple (the `reghdfe` header prints the padded form in 7 open-list packages, no unpadded form is witnessed there); only blanks go, on both sides.
- **The `ttest` title row (.45).** `ttest-header-titles` rewrites the `Group |` title of `ttest ..., by()` (old `Std. Err.  Std. Dev.  [95% Conf. Interval]`, new `Std. err.  Std. dev.  [95% conf. interval]`; the only number is the level, equal on both sides) as a fixed-template entry. The one-sample `Variable |` title has no older-release witness and is not rewritten. The newer coefficient-table title prints `Std. err.` with a capital S when no stub row is above it and `std. err.` under a `Robust` or `Linearized` stub; the context entries of `.34` read the older title into the matching form, so no case fold of `Std. err.` is used. A scorer that does not implement the context column may fold the capital form to the lowercase one as an interim row (`title-std-err-case`), stating that it can hide a capital S under a stub; that row is withdrawn when the context entries are in the table both scorers read.
- No entry may contain a digit or change the sequence of numeric tokens. What the open harness checks (`tests/unit/test_wording_table.py`): every entry's regex and replacement contain no literal digit (group references such as `\1` aside); every entry has a sample line in the test, written by us; the sample matches the entry; rewriting it leaves the sequence of numeric tokens unchanged; and so does rewriting each variant of the sample with a digit inserted at one position, wherever the entry still matches. A sample must hold numbers unless the entry is marked text-only: `merge-result-header` rewrites a line that never holds a number, so its sample has none, and the test checks that no variant with a digit matches it. A new entry without a sample fails the test. These are checks on samples, not a proof over all lines. Numbers are never normalised.
- **Context column (added in .34).** An entry may carry a fifth column, `context`, that says when it applies; the file's header comment defines it and both scorers read it as data (no command name, case id or log hash in scorer code). An entry without the column behaves exactly as before. The column reads the line directly above the line being rewritten: the previous output line **of the same side** (its own text as printed, after the join of `> ` continuation lines of section 2; never the partner line of the other side; the first line of an output has none). A *blank-stub row* is a line with only spaces before its first `|`, that `|` in the same character column as the first `|` of the line being rewritten, and a non-blank label after it. `above=stub:REGEX` applies the entry only when the line above is a blank-stub row whose whole label matches REGEX; `above=nostub` applies it only when there is no line above or it is not a blank-stub row at that column. The old coefficient-table titles use it: under a blank-stub row labelled `Robust`, `AI robust` or `Linearized` the title is read as lowercase `std. err.`; with no such row above it (plain fits, `lincom`, `test`, a variance row at another column) as capital `Std. err.`; under any other label (`Het-corrected`, `Drisc/Kraay`) neither entry fires and the title stays a miss. The same two entries read `Con\s*f\.`, so a title the older log wrapped as `Con` / `f. Interval]` is read too. Case-blind folding of `std. err.` is not used: it would accept a capital-S title under `Robust`, which the newer release never prints. Strict layout never uses the table.
- Table version = the file hash, printed with the rules version in every run.
- The engine prints the newest wording the open set has witnessed. It is not asked to print several.

**8.3 What the table cannot do, and is not allowed to hide.** A held-out log from a release whose wording is not in the table scores `WRONG`. Every held-out run therefore also reports `wrong_blocks_numbers_equal`: `WRONG` blocks whose numeric tokens, in order, equal the expected ones after rewriting. That count is the visible cost of release wording. Wording seen only in held-out logs is never given to builders, so the table cannot be extended from held-out misses; only the count is shared. The held-out scorer computes this count; the open harness (`harness/logmatch.py`, `harness/run.py`) does not yet (change log, .3). The `ttest` footer is not covered by an entry (`Ho:` against `H0:` is a letter against a digit, so no entry can map one to the other without a digit or a changed numeric token); those blocks stay `WRONG` and are counted by `wrong_blocks_numbers_equal`. Census reach, counts only: the old `Ho:` line in 54 of 1,214 packages with readable logs, the new `H0:` line in 24.

**8.4 Not allowed:** dropping or inserting lines (except the one optional line of 8.5), case-folding the whole line, or any normalisation of digits.

**8.5 The missing-file note before a write note is optional (added in .27, 2026-11-26).** Reason: a command that writes a file prints `(file NAME not found)` (older releases `(note: file NAME not found)`) first when the file does not exist yet, then its write note; when the file exists, only the write note. The line records the directory before the run, not the engine or the release: one release prints both forms for the same command. The authors' directories held earlier outputs; a fresh replay directory holds none. Every number is equal in both forms.
- **The rule.** In the output of a block, after the 8.1 join, a line that is exactly `(file NAME not found)` or `(note: file NAME not found)` and is **directly followed** by a write note of the classes below for the **same NAME** (equal as printed; digits are never normalised) is dropped, on both sides, before any comparison. It applies to the headline and to strict layout, and to the plain (unjoined) output an unread echo is compared on. Each missing-file line is judged with the line after it, so a block with several writes drops each one that qualifies. The line is judged on its own side: the author's NAME and the engine's NAME need not be equal.
- **Write-note classes** (a single line, NAME is the text as printed, FMT any text): `(output written to NAME)`; `file NAME saved`; `(file NAME saved)`; `file NAME saved as FMT format` with FMT other than `.dta`; `(file NAME written in FMT format)`.
- **Not covered, stays exact:** a missing-file line followed by anything else (a blank line, another command's note, `(Created by command margins; ...)`, a postfile or `use` note), or by a write note for another NAME; a note wrapped over several lines (except a tempfile note 8.1 has already joined); `file NAME saved as .dta format` (one form only in the open list, below). Only the missing-file line is optional: the write note itself is still compared. The other direction is the same rule: an engine that prints the line against an author's log without it is credited too.
- **Evidence (open list only; class counts as lines with the missing-file line first / the write note alone, with logs in brackets; release read from the coefficient title, `Std. err.` newer, `Std. Err.` older, logs with neither or both are not counted):**

  | class | newer | older |
  |---|---|---|
  | `(output written to NAME)` | 6 (3) / 98 (19) | 13 (3) / 89 (16) |
  | `file NAME saved` | 4 (1) / 310 (9) | 4 (2) / 17 (5) |
  | `(file NAME saved)` | none | 7 (1) / 13 (3) |
  | `file NAME saved as FMT format` | 1 (1) / 68 (11) | none |
  | `(file NAME written in FMT format)` | none | 7 (1) / 13 (3) |
  | `file NAME saved as .dta format` | 0 / 6 (1) | none |

  A class is listed when both forms are witnessed within one release (8.2: one log with the line, one without). The last row shows one form only and is left out.
- **Effect on the open set at the change:** see the change log.

**8.6 Blank lines in a `margins` header (.30, headline only).** The older release prints a blank line after each label line of the `margins` header (`Expression`, each `N._at`), so the number of blank lines grows with the number of `_at` rows (open-list logs: 2 to 49 before the first table rule, in 4 packages); the newer release prints a fixed few (2 to 4, in 5 packages). The table cannot absorb this (8.4 forbids dropping lines). Rule: when an output starts with a line beginning `Predictive margins`, `Average marginal effects`, `Conditional marginal effects` or `Adjusted predictions` and holds a line of 20 or more dashes, blank lines before the first such line are not compared in the headline. It is tried only when the plain comparison fails, on both sides, and can give a headline match, never a strict one. Blank lines after the first rule, line order, every non-blank line and every number are compared as before.

**8.7 The `set matsize` deprecation notice is optional (.33, headline and strict, both sides).** The newer release prints `set matsize ignored.` and, directly after it, one explanatory line that starts `Matrix sizes are no longer limited by c(matsize)` after `set matsize N`; the older release prints nothing, and so does the engine. The table cannot hold this (8.4 forbids dropping lines), so it is an optional-line rule like 8.5. The line `set matsize ignored.` (trimmed) together with the line directly after it, when that line starts as above, is dropped on both sides, in the joined output, the unjoined output and the output re-joined for an echo read from the do-file. Each of the two lines alone, a blank line between them, extra text on the first line, or a different second line stays as printed. A block whose only output was the notice becomes silent and needs its witness (section 2). Evidence (open-list logs, counts only): with the notice, 3KKGGB log 6054477, 1 echo (one `set matsize` in the log, notice present); without it, G1UYL0 logs 4641898, 4641899, 4641908, 4641917 and 4641927, 1 echo each, banner `13.0` (older release), nothing after the echo. Not covered: any other wording of the notice. The engine-side census count (110 silent echoes in 29 packages, 18 printing the notice in 8) was not recounted by the held-out side.

**8.8 Graph-export note paths relative to the witnessed directory (added in .38, 2026-11-27).** Reason: a `graph export` prints the file it wrote under the directory the run was in: the authors' log shows an absolute path under the directory their own `cd` printed, the engine prints the name it was given. The directory records the machine, not the command or its output.
- **The rule.** In the output of an aligned `graph export` block, the notes `file P saved as FMT format` and `(file P written in FMT format)` are compared literally first; if they differ, each side's P is rewritten to R by R-rel, and the row compares equal when the literal or the rewritten lines are equal.
- **R-rel.** Author side: W is the one absolute directory printed by the last `cd`, `chdir` or `pwd` block earlier in the same recorded session (a block with exactly one non-blank output line shaped as an absolute directory, section 6); with no W the note is left as printed. P is rewritten to R when P = W + separator + R, R has no empty, `.` or `..` part, and R equals the command's own file argument (relative, no macro character), or that argument + `.` + one extension when its last part has none. Run side: the same test against the run directory the engine was given; a relative note stays as printed. Anything else is left as printed.
- **Never:** a separator is not converted, `./x` is not `x`, case is not folded, a different file name, extension or sub-directory is not equal. Every other write-note class stays literal (a `~/...` note, `(output written to NAME)`, and every other absolute path stay as printed).
- **8.5 and the rewritten name.** The optional missing-file note (8.5) of an export block is judged on the rewritten names when its own path is rewritable by the same test.

**8.9 A save note on the authors' own path (.41, headline and strict, both sides).** Reason: a `save` on an absolute path prints its notes with that path. The authors' log shows their machine's path and wraps a long one over continuation lines; the engine prints the same notes, on one line, with the path it wrote to. 8.1 joins only a tempfile path and 8.5 reads only an unwrapped line, so such a block scores `WRONG` on the path with every number equal. File existence is 8.5's business and is unchanged here.
- **Join.** In the output that 8.1 joins (a `save` command or a .36 program call, read exactly as 8.1 reads it; an unread echo is never joined), a line that starts a note is joined with the next one or two lines indented exactly four spaces, with a single space, only when the joined text is exactly one complete note whose NAME is an absolute path (it starts with `/`, with a drive letter and `/` or `\`, or with `\\`). The notes are the missing-file line of 8.5, `(file NAME not found)` or `(note: file NAME not found)`, and the five write-note classes of 8.5: `(output written to NAME)`, `file NAME saved`, `(file NAME saved)`, `file NAME saved as FMT format` with FMT other than `.dta`, `(file NAME written in FMT format)`. Both lengths are tried and the longer complete note wins. 8.5 then judges the joined lines as it judges unwrapped ones, on each side alone.
- **NAME.** In the same outputs, after 8.1, 8.5 and the join, when both outputs have the same number of lines, two lines at the same position that are notes of the same class (the missing-file line, or one write-note class) have their NAMEs compared this way, and only this way: the engine's NAME is an absolute path below the directory the engine ran in (the run directory of section 6, .31); split both NAMEs at every `/` and `\` (empty pieces dropped); the engine's components below the run directory are R; the authors' NAME has more components than R and its last ones equal R one by one, as printed (letter case and every character compared). Then both NAMEs become `<RUNDIR>/` followed by R joined with `/`, and the lines are compared as section 2 says. The text outside NAME is still compared. The case's path map (.16) is not applied to NAME: under a map to a subdirectory the engine's R includes that subdirectory and the authors' path does not, so those notes stay exact. No open case saves on an absolute path under a map. Not caught: the authors' log does not say which of their folders corresponds to the run directory (8.8's witnessed directory needs a `cd` or `pwd` the open log for this rule does not print), so an engine save that leaves out a leading folder of the authors' path (engine `<RUNDIR>/f.dta` against authors' `.../data/f.dta`) is credited; see the known weaknesses.
- **Stays exact:** every other line; a wrapped line in the output of any other command, even a line shaped like a note (for example `graph export`), and in an unread echo; a note wrapped over more than three lines; `file NAME saved as .dta format` on a path that is not a tempfile (8.1 and 8.5 leave it out too); a NAME that is relative on either side; an engine NAME outside the run directory, or not starting `/`; an authors' NAME whose last components differ from R in any character, so a file saved under another name, or in a folder that is not the authors' (an extra or renamed folder), stays `WRONG`; a scoring run that does not know its run directory (a transcript scored alone). Nothing is removed from 8.1 or 8.5, and no line is dropped or inserted (8.4).
- **Evidence (open list only, counts).** Expected-log census of the 47 open cases (whole logs, reached or not): note lines with a non-tempfile path wrapped over continuation lines occur in one log only, VFVUVT `03_robustness_clean`, in the output of 10 `save` blocks: 7 missing-file lines and 10 `file NAME saved`, all absolute, all with exactly two continuation lines. No relative NAME is wrapped. Outside `save` output, 8 `file NAME saved as FMT format` lines with an absolute NAME (2 logs, `graph export`) are unwrapped and stay exact.
- **Effect on the open set (open rescore on the 47 cases, 6,595 counted rows, against the branch point):** 2 rows move, VFVUVT do l.98 and l.147 `save`, `WRONG` to strict `MATCH`; 11 silent rows between them gain their witness (section 2); 0 `MATCH` lost, 0 new `WRONG`, every other row unchanged. The other rows whose output differs in a note are not this rule's: a tempfile note worded `saved` against `saved as .dta format` (1, 9SGB7P), and a `graph export` note with an absolute NAME against a relative one (1, QQGCLX).

## Known weaknesses of these rules (stated, not fixed)

- Top-level command counting makes a long loop worth one command. A package built on loops under-weights its real work.
- `APPROX` accepts a one-digit difference in the last printed place. For a value like `0.001` that is up to 100% relative error. The `APPROX` flag and the strict score exist for that.
- The witness rule credits a silent command on evidence that a later output is right. It does not prove the silent command was right.
- Without the engine's process status, the scorer cannot tell a displayed line shaped like a stop line from a real stop, or a finished run from a killed one (section 3, .21). It then withholds credit in both cases. The open harness always passes the status.
- The scorer compares displayed echoes, not do-file text, for every echo it reads from the log (section 1, .17). A difference the display or the whitespace normalization hides, such as a tab against blanks inside a quoted string, is invisible to it.
- Under a declared map (section 6, .16) a `cd` block counts and never earns headline credit, so such a case cannot be
  fully matched in the headline even when every other block matches.
- 8.9 (.41) compares a save note's absolute NAME by the engine's components below its run directory against the last
  components of the authors' NAME. The authors' own root is not in their log, so a save that lands one or more folders
  higher than the authors' (the engine leaves out a leading folder) still matches when the file name and the folders
  the engine did print agree.

## Lists used by both implementations (2026-11-24.2)

Kept here so the two scorers cannot drift. A change is a rules change.

- **Not counted (session settings):** `set more|rmsg|linesize|pagesize|scrollbufsize|trace|tracedepth|logtype`,
  `version`, `pause`, with or without `capture`/`quietly`, when the scorer reads the echo (section 1). Also
  comment-only blocks the echo proves are comments (section 1) and `log using|close|on|off` blocks the scorer reads.
  An unread echo of any of these is counted (section 1, *Not counted*).
- **Volatile, clock and machine:** `c(current_date)`, `c(current_time)`, `c(hostname)`, `c(username)`, `c(pwd)`,
  `c(memory)`, `c(processors*)`, `$S_DATE`, `$S_TIME`; commands `timer`, `pwd`, `query`, `creturn`, `memory`, `about`.
- **Set aside under a declared map (.16):** the one output line of `cd` and `chdir`, with at most one
  `capture`/`quietly`/`noisily` prefix (section 6).
- **Volatile, random numbers:** the functions `runiform runiformint rnormal rbinomial rpoisson rbeta rchi2
  rexponential rgamma rhypergeometric rigaussian rlogistic rnbinomial rt rweibull rweibullph` anywhere in the
  command; the commands `bootstrap bs bsample simulate sample splitsample permute rwolf rwolf2 wyoung` (the last three
  added in .32) in command position (start of
  the command after `capture`/`quietly`/`noisily`, or after a prefix colon). `if sample==1` is not RNG.
- **Bootstrap interval:** 2,000 package-level resamples, seed 20261124, 2.5% and 97.5% order statistics.

## Rulings when .2 was adopted (2026-11-24)

1. **Integers exact: accepted.** Rule `.1` let `1000` match `1001`, which passes a wrong N or degrees of
   freedom. The held-out scorer's authors measured the defect; `.2` fixes it.
2. **Witness rule as the headline: accepted.** The unwitnessed figure is reported beside it.
3. **Random-number exclusion: accepted**, with the excluded counts and the no-RNG score always printed next to the
   headline, in public too. The engine still has to run an excluded command: if it stops there, every later
   block is `NOT_RUN`, so an unsupported `bootstrap` still costs the rest of its do-file.
4. **An unrecognised command is `UNSUPPORTED`** (exit 2), whether it is a built-in the engine lacks or a
   user-written command. The engine cannot tell them apart and must not continue. `capture` does not turn an
   unsupported command into a return code.

## Change log

- 2026-11-24.43 (2026-12-05): section 2, blank echoes take no part in alignment. Reason: on the open case HWMZII
  the last counted block of the authors' log (an `asdoc xtreg` at expected-log l.639) scored
  `NOT_RUN` with `why = not run`, although the engine printed that block and its output matches (0 approx). The log
  prints three blank echoes before it, the transcript one blank echo before it and a closing empty prompt after it.
  The subsequence counted blank echoes as commands, so the longest run it found paired the transcript's closing `. `
  with the log's second blank echo and left the block itself unpaired. Blank echoes are not counted (section 1); they
  now take no part in alignment on either side, keyed on the echo kind alone, not on a case, package or command.
  Effect, open set on main of 2026-12-05 (48 case records, 6,603 counted rows), the same retained transcripts
  scored by the base and by this rule: exactly 1 row changes, that block, `NOT_RUN` to `MATCH` (0 approx) after its
  output was compared; `MATCH` 3,818 to 3,819, credited 3,731 to 3,732, 0 `MATCH` lost, 0 other rows change. On the
  transcripts of the open run of the same day before the `asdoc xtreg` build (6,603 rows) 0 rows change. Tests:
  `tests/unit/test_logmatch_rule43.py` (invented logs: the witnessed shape now pairs the last block; a transcript that stops before the last block keeps it `NOT_RUN`; equal blank counts unchanged; a stop on a closing blank falls by
  `.28`). Consequence, pinned at review: a stop whose record ends the transcript's blank last block is now unaligned
  and `.28` places it on a counted row (`ERROR`, `UNSUPPORTED` or `CRASH` there, the rows after it `NOT_RUN`). Before,
  that blank could pair with one of the log's uncounted blank echoes, so the stop showed on no row and the next counted
  row read `NOT_RUN` (`not run`). Credit is the same either way; no open row has this shape. The held-out scorer is
  told before its next scoring run.
- 2026-11-24.44 (2026-12-05): section 6, a converged EE-criterion solver trace before a table is optional.
  Reason: `teffects ipw|aipw` print `Iteration k:   EE criterion =  x` lines whose values are
  estimating-equation residuals at machine precision; the engine prints the tables without them (the ruling
  that accepted the `teffects` build), so once those blocks are reached each would score `WRONG` with every number equal. Census (counts
  only, 3,332 logs, exact line shape): 72 lines, 36 runs, 5 logs, 5 packages (24 runs after `mediate`, 12 after
  `teffects`); every run 2 lines from `Iteration 0`, the block's first output, followed by one blank line; 0 values
  above 1e-10, largest 2.733e-11 (4 `Iteration 0` lines above 1e-11), last lines at most 1.012e-17. The figure "558
  lines in 24 logs" in that ruling does not reproduce with this shape; looser patterns pull in other
  traces (`GMM criterion` alone is 300 lines), which this rule does not cover. Open set, retained transcripts of the
  48-case open replay of the queued land chain, rescored by the .41 tree and by this tree: 0 rows change
  (credited 3,612 both; the six 5T2U2K `teffects ipw|aipw` rows are `NOT_RUN` behind `grc1leg`, do l.320; 0 rows set
  aside). Positive control: the open 5T2U2K expected log scored against itself with its 12 trace lines and their
  blank lines removed: the six rows `WRONG` under .41, `MATCH` under .44 (all six set aside), every other row the
  same; against itself unchanged, nothing set aside. Tests: `tests/unit/test_logmatch_rule44.py`. Implementations:
  open harness labelled .44; held-out scorer (`hscore`) not yet; until it implements this point, the two scorers
  differ on such blocks and the held-out number counts them `WRONG`. `.42` is written below.
- 2026-11-24.46 (2026-12-06): section 6 (.16), a run under `ose run --author-paths resolve` (decisions §23) also
  declares a map. Reason: the open harness now passes that flag for every case in place of hand-written `path_maps`,
  so every open run is one whose authors' `cd` lines the engine has redirected; the `cd`/`chdir` output this point
  sets aside is the same kind of output under either route. Open set, the 48 cases on main of 2026-12-06 scored by the
  .44 tree with the old maps and by this tree with the flag and two kept map entries: 0 rows change class, 0 `cd`
  blocks newly set aside (the six formerly mapped cases replayed one by one; whole-open in the land rescore).
  Implementations: open harness labelled .46. Held-out scorer: this point applies to a held-out run only if its
  runner passes the flag; Applied decides that and reports the effect under its own label. `.45` is a held number
  (release header spacing, ruled 2026-12-06) for a rule not in this text yet.
- 2026-11-24.45 (2026-12-06, written after .46 under its held number; open harness label .46+45): section 2, a
  title word broken by a narrow console is one token; section 8.2, spacing-only entries (`f-header-dof-pad`) and the
  `ttest` title row (`ttest-header-titles`), with the capital `Std. err.` left to the `.34` context entries; section
  8.3, the `ttest` footer stays uncovered. Reason: the older `regress` header pads the F degrees of freedom (102 open
  `WRONG` rows, numbers equal) and a narrow-log title row (128 open `WRONG` rows, numbers equal). Section 2 applies
  from this version. The two entries are in the next table revision, not in the reporting table yet: the reporting
  table changes once, with the held-out catch-up, and is labelled a table change. Open set, the 4 cases that move,
  engine of 2026-12-06: on the reporting table, section 2 alone moves 39 `WRONG` rows of one case to `MATCH`; with
  the `.34` context entries and the two new entries, 230 (92 + 10 + 126 + 2), the same rows as the held-out scorer's
  interim table with its case-fold row; none lost, strict layout unchanged. Census reach, counts only: the padded
  header in 113 of 1,214 packages, a title word split at a `> ` break in 17. Implementations: open harness labelled
  .46+45; the held-out scorer labels its own version `.33+43+44+45`.
- 2026-11-24.42 (2026-12-07, written after .46 and .45 under its held number; open harness label .46+45+42): section 1,
  a `;` glued to the word `delimit` is a directive, and leftover directive output is reported outside the score.
  Reason: the scorer counted `#delimit;` (no blank before the `;`) as an ordinary command, and the authors' log prints
  `delimiter now ;` after it where the engine prints nothing, so each one was a counted `WRONG` row; the do-file reader
  also stayed in CR mode after it, so wrapped `;` statements could not be read. Census (counts only, taken 2026-12-04,
  no log text printed): 32 logs carry a bare `#delimit;` (176 occurrences, every one followed by `delimiter now ;`) and
  1 log carries `# delimit;` with `clear;` on the same line (deposit 25198); no open-list package carries either form. Only the witnessed form
  is read (`^#\s*delimit;(?:\s*clear\s*;)?$`, shared by the log reader and the do-file reader); `#d;`, `#delim;` and
  other trailing text are unwitnessed and stay counted. The ruling of 2026-12-04: the
  denominator comes from the authors' log, so a line only the engine prints adds no counted row, a line only the
  authors print adds none, and a canonical `#delimit ;` never gets one. The counted `WRONG` row of the combined repair
  proposed beforehand is therefore not used. What the comparison of a directive block's leftover output found is reported beside the
  score: `directive_residual` in the case's `results.json` and `directive_residual_cases` in the summary, in no ratio
  (section 1, *Directive, not counted*). Open set, the 48 retained transcripts of an open run of 2026-12-05 (6,595
  counted rows), rescored by the .46+45 tree and by this tree: 0 rows change, 0 summary counts change (credited 3,753,
  strict 3,423, `WRONG` 84, both), 0 `directive_residual` entries; the open set has one directive block, and it was
  compared. Controls, invented logs (cases G, M, C, S, O, T of the 2026-12-04 candidate, with and without the do-file): the 48 rows are
  the same as that candidate's. Tests: `tests/unit/test_logmatch_glued_delimit.py`. Implementations: open
  harness labelled .46+45+42; held-out scorer (`hscore`) not yet: until it implements this point, the two scorers
  differ on a log with a glued directive (the denominator and the do-file reading), and only the open harness reports
  the residual.
- 2026-11-24.42 text rulings (2026-12-08), no rule number, no rule text change: three readings where the text was
  silent, asked by the held-out scorer during its catch-up to this text and settled to the open harness's reading.
  (1) Sections 8.1 and 8.9: a line starts a wrapped note only when it holds the note's opening words and the start of
  NAME; a first line with no NAME (`file` or `(file` alone, NAME on the next line) starts no note. Every wrapped note
  in the open evidence has NAME beginning on its first line (VFVUVT, 17 lines). (2) `.35`: only a row with a non-blank
  label before `|` has the zero-row shape, because the text keeps the row label compared; a blank-stub row is a
  different kind of line (`.34`). (3) Section 3 (`.28`): a stop aligned with a block that takes part in alignment but
  is not counted (section 1; a settings echo still aligns, `.43`) marks no row, and every later block is `NOT_RUN`,
  the same outcome as the no-follow case in `.29`; `.28` places only an unaligned stop. Credit moves under none of the
  three. Effect: the held-out scorer now reads all three this way and agrees with the open harness on ten open runs
  (190,824 rows, 0 differences, strict flag included) and on invented logs (0 differences in every family); on the
  held-out sets, 0 rows change, counts only. Open harness: no code change.
- 2026-11-24.41 (2026-12-03): section 8.9, a save note on the authors' own path. Reason: once the engine ran the body
  of VFVUVT `03_robustness_clean` (`decode`), its `save` blocks at do l.98 and l.147 scored `WRONG` with every number
  equal: the authors' log prints each note with an absolute path on their machine, wrapped over two four-space
  continuation lines, and the engine prints the same notes on one line with its own path. 8.1 joins only a tempfile
  path, 8.5 reads only an unwrapped line, and 8.8 (.38) covers `graph export` under a witnessed directory; that log
  prints no `cd` or `pwd`. Count first (47 open cases, 6,595 counted rows, on the .36 tip): rows reached, not
  `MATCH`, differing only in notes: 2 wrapped with an absolute NAME that differs (those two rows), 0 wrapped with an
  equal NAME, 0 unwrapped `save` notes with a differing absolute NAME; 140 `MATCH` rows carry a note, none wrapped
  (126 relative NAME, 14 tempfile). Candidates compared before scoring: the join alone or the NAME comparison alone
  moves 0 rows; the join with NAME set aside, compared by file name, or compared by the engine's components below
  the run directory each moves the same 2. The last was chosen as the strictest of the three. Effect: those 2 rows
  `WRONG` to strict `MATCH`, 0 `MATCH` lost, 0 new `WRONG` (the counts with .37 and .38 below it are in the land's
  record). The path map is not applied to NAME (notes under a map stay exact; none occurs). Its known weakness, a
  left-out leading folder, is listed above. `.39` (the do-file order walk over multi-line echoes) keeps its number
  and is written below; `.40` (section 9, SMCL) keeps its number when it folds. The held-out scorer
  is told before its next scoring run.
- 2026-11-24.39 (2026-11-27): the section 1 (d) order walk also covers multi-line echoes. Reason: (d) walked only the
  echoes the points before read as plain, so a multi-line echo was read by its place with no order requirement; with
  the .37 preamble, a do-file whose `catplot` statements for topics 2 and 3 were swapped still read the eight
  multi-line `catplot` echoes of the QQGCLX log (+8 rows) although the log's order is not the do-file's. The walk now
  includes each multi-line echo that has a place (text in section 1 (d)); one with no place stays unread and out of
  the walk; a one-line unread echo stays out of it. The .37 preamble ends at the first echo of either kind that has a
  place. Reach, counts only, measured twice. On the .37/.38 tree, against the saved open transcripts (47 cases, 6,276
  rows; the two open replays and the daily score), and again on the .41 tree (2026-12-03), rescoring the transcripts
  of that land (48 case records, 6,595 counted rows): 0 rows change class either time. On the first, the (d)
  verdict is unchanged for all 47 cases (36 of them have placed multi-line echoes that the walk now covers, none out
  of order). On both, no `MATCH` is lost, QQGCLX keeps its 24 `MATCH` rows and the 3 G1UYL0 rows read through the
  .37 preamble stay `MATCH`. Controls on the real QQGCLX do-file and log (rows `AMBIGUOUS` to `MATCH` against the same pair with (d) off): unchanged +8; the
  two swapped statements +0 (+8 on .38); one statement replaced by a copy of its neighbour +7 (same on .38); one
  statement deleted +7 (same); an undeclared echo before the statement +0; the `use` echo moved after the first
  `catplot` +0; the same six counts on the .41 tree. Set before the next scoring run; the held-out scorer implements
  the same text.
- 2026-11-24.38 (2026-11-27): new section 8.8 (written as 8.6 on a base that did not yet carry `.30`'s
  8.6 and `.33`'s 8.7; renumbered at land, text unchanged), graph-export write notes compared relative to the witnessed
  directory. Reason: the open QQGCLX log prints `file <author directory>/figure1.pdf saved as PDF format`, the path
  under the directory the authors' own `cd` printed; the engine prints `file figure1.pdf saved as PDF format`.
  Output equal in every other respect, the row scored `WRONG` on a directory that records the machine. Reach,
  counts only, on the saved open transcripts (47 cases, 6,276 rows): exactly 1 row changes, `WRONG` to `MATCH`
  (the `graph export "figure1.pdf", replace` block); every other row is unchanged. Of the 57 `graph export` notes
  in the 47 expected logs, 48 are already relative and 9 are absolute (QQGCLX 6, PXAPMY 3), each under a directory
  its own `cd` or `pwd` printed; the rewrite changes no other row. Controls that stay `WRONG` (both scorers):
  another file name, another extension, a case change, `sub/`, `../`, `./` or `//` before the name, an absolute
  path in another directory, the run directory followed by `x`, trailing text, no witnessing `cd`, a `cd` printing
  another directory, a `cd` printing a directory that is only a string prefix, a `cd` only after the export, a
  name that differs from the command's file argument, a `(output written to ...)` or `~/...` note. Set before the
  next scoring run; the held-out scorer implements the same text.
- 2026-11-24.37 (2026-11-27): section 1 (d) allows a leading preamble. Reason: the open QQGCLX log opens with two
  plain echoes the deposited do-file does not hold (a `use` and a `cd`, both through a macro the do-file never
  defines: commands run before the do-file in the same session). (d) declined the whole do-file read for the case,
  so its eight multi-line `catplot` echoes scored `AMBIGUOUS` although their output equals the engine's; each of the
  eight binds to exactly one do-file statement, in order, with nothing extra after the two setup echoes. Reach,
  counts only, on the saved open transcripts (47 cases, 6,276 rows): (d) newly holds for 7 cases (QQGCLX; 3KKGGB,
  whose log opens with a `cd`; the five G1UYL0 cases, whose log opens with a `do` of the do-file itself). 11 rows
  change, all `AMBIGUOUS` to `MATCH`: the 8 `catplot` rows, and 3 in G1UYL0 (an echo with a wrapped trailing `//`
  comment and a last statement, read from the do-file in two of the five cases); no `MATCH` is lost and no
  row changes class otherwise. The three G1UYL0 rows are on the saved runs of both earlier open replays. Planted
  cases that still decline the whole read: a preamble echo with a `> ` continuation, a `#delimit` line before the first
  placed echo, an unplaced echo after the first placed one, a log with no placed echo at all. Set before the next
  scoring run; the held-out scorer implements the same text.
- 2026-11-24.36 (2026-11-27): the 8.1 join also applies to a call to a do-file program that saves. Reason: the open
  HNPXO1 Table 8 log prints the wrapped tempfile save note (`file .../St....00000N saved` / `    as .dta format`)
  inside 4 blocks that call `psm_did`, a program the do-file defines (lines 87-107) whose body holds the `save`.
  8.1 joined only in the output of a direct `save`, so those four rows scored `WRONG` on a path wrap with every
  number equal. Reach, counts only: with the join gated on a program that saves and does not display, 4 of the
  6,268 rows on the 47 open cases change, exactly those 4, `WRONG` to strict `MATCH`; every other row is
  unchanged. Planted defects in those blocks all stay `WRONG`: a changed note text, a missing note line or
  suffix, a changed coefficient, observation count or dropped-observations line, an authors' continuation that
  is missing, indented five spaces or reworded. A join on the output of every plain echo was rejected: it
  credits a `display` of note-shaped text printed on two lines against one (the .8 reason). The `display`
  clause closes the same case for a program that saves and also displays. A program that saves and calls
  another program that displays is not detected. Set before the next scoring run; the held-out scorer
  implements the same text.
- 2026-11-24.35 (2026-11-27): section 7, omitted-row numerical zeros. A paired coefficient row printed as an exact
  zero (coefficient `0`, t `0.00`, p `1.000`) whose SE and bounds are `0` or e-notation residue below 1e-8 has those
  three cells set aside in the headline; strict layout still compares them, and the score reports
  `numerical_zero_cells_set_aside`. Reason: the cells are zero in exact arithmetic and the residue printed beside them
  depends on the linear-algebra library, so no engine can be asked to reproduce it digit for digit. The rule was
  agreed with the held-out side before it was written here; it was first discussed under the number `.33`, which the
  `set matsize` text already holds, so it takes `.35`. Effect (counts): open set, 1 case, 4 blocks, 24 rows, 72 cells;
  census, strict shape in 8 logs, 198 lines; held-out g1/g2, 0 rows, so the two scorers do not differ on any scored row
  until the held-out copy implements it. Open harness: `_zero_row`, `_set_aside_zeroes`, `block_diff(zeroes=)`;
  `tests/unit/test_logmatch_rules35.py`. No tolerance change.
- 2026-11-24.34 (2026-11-27): wording table context column (8.2); the old coefficient-table titles read their case from
  the line above. Reason: the old release prints one title, `Coef.   Std. Err. ... [95% Conf. Interval]`, above a robust
  table and above a plain/`lincom` table; the newer release prints lowercase `std. err.` with a variance row above and
  capital `Std. err.` without. The two title entries (`t` from .4, `z` from 2026-11-25) always read lowercase, so every
  old-log table without a variance row was `WRONG` on its title line whatever its numbers (one open log: 87 `lincom`
  rows, 522 of 522 numeric tokens equal, all `WRONG` on that line). Evidence (counts, open list and admitted cached
  logs): newer titles 1,621, 0 disagree with the line above (1,063 under a variance row lowercase, 558 without capital);
  old titles anchored by their command or by a printed constraint: 530 under `Robust` consistent with lowercase and 116
  `lincom` consistent with capital; 1,822 old titles stay unresolved by that census, which is why other labels get no
  rewrite. The `Con\s*f\.` split is accepted for the `t` and `z` titles (the older log wraps `[95% Con` / `f. Interval]`
  at a narrow width; same routine, label-only). Case-blind folding was considered and refused (it accepts a capital-S
  title under `Robust`). The number `.34` is taken because `.33` is the `set matsize` text and the held-out copy already
  carries it. Both scorers implement the condition separately from this text and agree on the same fixtures. Open
  harness: `reword`, `line_cmp`, `lines_cmp` and `block_diff` carry each side's previous output line;
  `tests/unit/test_logmatch_titlecase.py`, and two new samples in `test_wording_table.py`. The table:
  `coef-table-titles-t` and `-z` (lowercase, `above=stub:Robust|AI robust|Linearized`), new
  `coef-table-titles-t-nolabel` and `-z-nolabel` (capital, `above=nostub`), every other entry byte for byte as before.
  Effect (counts): open set, 47 cases, saved transcripts of the `.32` score: 0 `MATCH` lost, 11 gained, all in one
  package (9 from the `Con`/`f.` split under a `Robust` row, 3 `lincom` titles from the capital reading; rows
  listed in the hand-back); 3 later silent commands gain a witness. No tolerance change, no engine change.
- 2026-11-24.33 (2026-11-26): section 8.7, the `set matsize` deprecation notice is optional, and the shared text
  now carries `.29` and `.30`. Reason: the held-out scorer wrote 8.7 into its own copy of these rules as `.32`
  before this file's `.32` (`rwolf`, `rwolf2`, `wyoung`) was written here, so
  one label meant two texts. `.29` (timing line, section 6; the no-follow stop, section 3) and `.30` (blank lines in a
  `margins` header, 8.6) were also only in the held-out copy. This file is the one text both scorers follow, so all
  three are copied here word for word from the held-out copy, with 8.7 renumbered `.33`; their change-log entries are
  below under `.29` and `.30`, and the held-out scorer's 8.7 entry now reads `.33`. No behaviour changes on either side:
  the held-out scorer already implements `.29`, `.30`, `.32` and 8.7 and relabels itself `.33`; the open harness keeps
  the label `.32` and does not implement `.29`, `.30` or `.33` yet (until it does, the two scorers differ on the rows
  those rules touch: the VFVUVT timing lines, old-release `margins` headers, the 3KKGGB `set matsize` notice). Rule
  for later: a scorer-side rule takes its number here first, then is implemented.
- 2026-11-24.32 (2026-11-26): `rwolf`, `rwolf2` and `wyoung` join the random-number commands of section 6 and
  the shared list. Reason: each one resamples the data with the RNG and prints bootstrap p-values next to the
  model's own, so its block consumes the generator exactly as `bootstrap` does, which the list already excludes
  (rule 3 of 11-24). No engine can be expected to reproduce another program's draws. Reach, counts only: census
  `rwolf2` 2 echoes in 2 logs, `rwolf` 25 in 2, `wyoung` 5 in 2. The open case that motivated it (EX9SDT
  Appendix, do l.175) prints the model p-values, which the engine reproduces, beside two resample columns that
  no generator but the authors' can. Command position only, as for the other RNG commands. Set before the next
  scoring run; the held-out scorer is told before that run.
- 2026-11-24.31 (2026-11-26): section 6 sets aside the last output line of a block when it is a machine directory
  Reason: the community program `reg2hdfespatial` changes to a
  scratch folder and back, so every block it prints ends with the working directory. In the open H0TT9U log 70 of 70
  `reg2hdfespatial` blocks end that way and 0 of 14 `ols_spatial_HAC` blocks; census, counts only: 148 echoes in 3
  packages, all 148 with a drive-letter path as last line (70 with a blank inside), none the only line of its block.
  The engine prints its own working directory there, so the two blocks the open rescore reaches
  (do l.100 and l.120) differed from the authors' log in that line alone and scored `WRONG`, with every number equal.
  The text sets the line aside by its shape and by what the engine printed, not by command, and not by a declared map:
  H0TT9U declares no `path_maps` and has no `cd` for one to map, so a map requirement would have asked for an empty
  declaration. A rule that had to name `reg2hdfespatial` was rejected beforehand. Other census blocks whose last line has
  that shape and whose output has more than one line: 14 in 6 packages (`foreach`, comment lines, one `regress`);
  the rule fires on one only if the engine's last line there is exactly its run directory.
  Checks: `tests/unit/test_logmatch_dirline.py` (12); open set, 44 retained transcripts, 5,922
  rows: 0 rows move (those transcripts were written before the engine printed that line); replay of the H0TT9U case with an engine that prints it: do l.100 and
  l.120 `WRONG` to `MATCH`, matched 18 to 20, `WRONG` 2 to 0. The held-out scorer implements the same text (its own
  tests and a 60,000-log differential, 0 differences). `.29` (timing line) and `.30` (`margins` entries and blank-line
  rule 8.6) are held-out text that the open harness does not implement; the open harness label is `.31` because this
  change is the one new in the shared text, not because those two are in.
- 2026-11-24.30 (2026-11-26), held-out scorer: three label-only wording entries for the `margins` block and one blank-line rule (8.6), from a request for the `Model VCE    : Robust` line (3ZVRIQ `margins, at()`, scored `WRONG` with every number equal). The block needs more than that line. Entries: `margins-header-label-pad` (`Model VCE`, `Expression`, `N._at`: padding before the colon), `margins-dydx-wrt-label` (`dy/dx w.r.t. :` to `dy/dx wrt:`), `margins-title-labels` (`Margin`/`dy/dx` title: `Std. Err.`/`Conf. Interval` to `std. err.`/`conf. interval`, `t` and `z`). Evidence is in the table's evidence column; no package prints both forms of any label. Over/At/Within have no padded witness and are not covered. Without 8.6 the 3ZVRIQ block still fails on its line count (26 lines expected, 21 printed: 7 blank lines against 2). After the entries and 8.6 that block's remaining difference is a difference in printed precision. The author log prints seven decimal places and the engine prints six. An invented pair with the same precision difference is `.4821367` and `.482137`. The decimals rule requires the same number of decimal places, so the row stays `WRONG` until the engine prints all seven. Open set (42 cases, the open `rescore-line/main` transcripts, HEAD scorer against this one): 0 rows moved, credited 2,017 on both sides. Held-out, retained transcripts, no engine run: g1 and g2 aggregates differ from `.29` only in the rules label. Tests: `tests/test_wording.py` (5 new, plus 3 samples for the digit-insertion check), `tests/test_rules30.py` (8); whole suite 277 pass. The open harness needs 8.6 to agree with this scorer on old-release `margins` blocks; the table entries arrive with the shared file.
- 2026-11-24.29 open harness (2026-12-03), no rule text change: `harness/logmatch.py` now sets the timing line aside as section 6 says (`drop_timing_run`, both sides, before the 8.1 join), so the two scorers agree on these rows. The engine stopped refusing `set rmsg on` the same day and prints no timing line. Tests: `tests/unit/test_logmatch_rules29.py` (invented logs). Open set on the private land chain tip of 2026-12-03, base vs this scorer and engine: only VFVUVT `03_robustness_clean` moves (`clear all` WRONG to MATCH, 23 rows NOT_RUN to unwitnessed MATCH); credited 3,544 unchanged, 0 MATCH lost, 0 new WRONG. Credit stays 0 there because the authors' log holds the body run first and a cut-off second run of the do-file's setup last, and the setup is the longer aligned stretch until the engine runs past `decode`.
- 2026-11-24.29 (2026-11-26), held-out scorer: section 6 sets aside the `set rmsg on` timing line (request for VFVUVT `clear all`, which scored `WRONG` with every number equal once the engine stopped refusing `set rmsg on`). Rule text and shape written from the census (26 logs, 13,193 timing lines): 2-decimal seconds 13,188 lines, 3-decimal seconds 5 lines (in 4 logs), one indented line (trimmed); the line is the last output of its command in every case; 0 timing lines remain in any block's output after the rule. First version of the rule set aside at most one line at the end of a block; the census showed `if cond cmd` printing two (23 blocks in one log), so it is the whole trailing run. Open set (44 cases, engine transcripts of `rescore-26963-ssc/merge`): the one `clear all` row goes `WRONG` to `MATCH`, `WRONG` 22 to 21, unwitnessed +1, credited unchanged at 1,966 of 5,915; no other row moves. Held-out, retained transcripts, no engine run: 2 of 130 g1 cases and 2 of 55 g2 cases have timing lines in the authors' log. g1: no class changes (credited 65, `WRONG` unchanged; only the with-output denominator moves). g2: 9 `WRONG` rows become unwitnessed matches (`WRONG` 17 to 8, `MATCH_UNWITNESSED` 60 to 69), credited 81 unchanged. The open harness does not have the rule yet; until it does, the two scorers differ on these rows and the open number counts them `WRONG`.
- 2026-11-24.29 text addition (2026-11-26), held-out scorer, no code change: section 3 now says where an unaligned stop falls when no counted expected block follows the last aligned one (it marks no row; the exit status and first-stop kind stay in the run record; the section 2 session-end fallback credits nothing). Case: VFVUVT `03_robustness_clean` in the open `rescore-26975-land/main` run (exit 1, 214 `NOT_RUN`, 0 stop rows; the pinned open harness: 20 `WRONG` rows that differ from the authors' log only by the `r; t=` line, which `.29` sets aside, so they become unwitnessed matches). Checks: `tests/test_stop_nofollow.py` (4); the held-out scorer and the pinned open harness agree on every row class and on credit for five invented shapes (no block after, exit 2 and 3, one counted block after, one silent block after) and on the silent-tail credit with exits 1, 2, 3 and a clean-end control.
- 2026-11-24.28 (2026-11-26): two readings the text left open are written down, and the two scorers now agree on them.
  Reason: on the open set after .27 the two scorers differed on 11 rows in 4 cases (G1UYL0 x3, 3KKGGB), the
  same 11 before and after .27. 9 rows came from one line of output wrapped by the authors' log (a dataset
  label after `use`, its last characters on a `> ` line): the open harness joined the `> ` line to the output line before it, the
  held-out scorer kept two lines, so `use` was `WRONG` there and the silent `set matsize`/`set maxvar` before it lost their
  witness. Section 2 now says the join. 2 rows came from the stop of the engine (`ssc install` is not in the authors' log):
  the text said an unaligned stop falls on the first counted row, which the open harness did, while the held-out scorer
  put it after the last aligned block and counted a blank echo and a comment echo that equal the engine's as aligned. The
  open harness put the stop on the first unaligned row even when counted rows before it were skipped and later ones
  were matched (a synthetic log with a skipped `cd` lost the match of the next row; no open case has that shape). Section 3
  now says: first counted row after the last counted aligned row. Open set at the change (41 cases, the same transcripts,
  table `93d3ccca…`): open scorer 1,915 credited of 5,214 before and after, 0 rows moved; held-out scorer 1,906 to
  1,915, now 0 row differences between the two.
- 2026-11-24.27 (2026-11-26): the missing-file note before a write note is optional (section 8.5). Reason: the engine
  now prints `(file NAME not found)` before `(output written to NAME)` when `replace` meets no file, as
  the authors' logs do when the file was absent. Their directories held earlier outputs in most logs, a fresh
  replay directory holds none, so the note was the only difference in 16 credited `esttab` rows and cost 27 silent
  rows their output witness (.18). The line is dropped on both sides before comparison when a listed write note
  for the same NAME follows it directly. No wording-table entry: the table never drops a line. Section 8.4 said the
  line stays exact until this entry had its evidence.
  Open set at the change (41 cases, table `96643746…`, rules .26 to .27 on the same engine): credited 1,870 to 1,913 of
  5,214. 16 `esttab` rows `WRONG` to `MATCH` (3 AZEOHU `.rtf`, 13 HNPXO1 `.csv`), 27 silent rows `MATCH` that regain
  their output witness (`est store`, `local mm`, `restore`), nothing else gains credit. Three rows change class or
  reason without credit: one 5T2U2K `.tex` row (`WRONG` to `AMBIGUOUS`, its echo is unread like the other three
  `.tex` rows) and two AZEOHU `graph save` rows (`WRONG` stays; the engine prints `file NAME saved`, the authors'
  older release `(file NAME saved)`, which is a wording question, not this rule).
- 2026-11-24.26 (2026-11-26): rule 2 says how numbers inside a token are compared. Reason: the open harness
  compared a number only when the whole token was one, so `(2317 missing values generated)` from an older release
  scored `WRONG` against `(2,317 missing values generated)`, against rule 2's "thousands separators ignored". The
  held-out scorer already compared numbers inside tokens, so the two implementations read one rule two ways (5 rows
  in one open case, ruling on the wording table: a separator is not a wording entry, because section 8 never
  changes a printed number). Both now apply the integer, decimal and exponent rules to every number in a token and
  require the text around them to be identical. Effect on held-out scores: none, the held-out scorer already did this.
- 2026-11-24.25 (2026-11-26): an open `/*` inside a `*` comment line makes the mode unknown; a closed one does not.
  Reasons: the held-out scorer marked the mode unknown after any `/*` inside a `*` comment line, which the text
  did not list, and so left 4 multi-line `coefplot` echoes in an open case unread where the open harness read them
  (the line there holds a pair closed on the same line, as in a path `"/a/*X*/"`). Whether a `/*` inside a `*`
  line opens a comment is not witnessed. For a pair closed on the line both readings leave the same state after
  it, so it stays read (section 1, .13: credit what every reading agrees on); for one left open they differ, so
  the mode is unknown from the next line. Open set at the change: 2 do-files hold a closed pair, 0 an open one,
  so the open score does not move.
- 2026-11-24.24 (2026-11-25): the transcript the harness scores is the run's own, and the text on equal error
  output states its conditions. Reasons: the harness wrote each run's transcript to one kept path per case. A rerun
  that timed out before the engine opened its transcript was scored with the previous run's transcript, so rows
  could earn credit for commands that this run never ran. Now each run writes into a directory made for it alone. A
  transcript left by a previous run is removed before the engine starts, and a run with no transcript of its own is
  scored with none. Also, section 3 said that an `ERROR` block whose output equals the authors' is a match. The
  scorer also needs both echoes read: from the log, or from the do-file under .15. The text now says so; the
  scorer is unchanged.
- 2026-11-24.23 (2026-11-25): the engine's stop record is found by its position, and a timeout reaches the scorer
  as a timeout. Reasons: under .22 the record was found by comparing text with the last block's output, so a
  command that printed the same line before opening a log, and then failed after the new header, lost the printed
  line instead and could score `AMBIGUOUS` or `MATCH` instead of `ERROR`. And the harness passed a timeout as exit 3,
  so the scorer could take an ordinary last line out as a record and lose the row's `CRASH`. Now the record is the
  transcript's last non-blank line, taken out at that position only; a timeout is passed as such and takes the
  `CRASH` with nothing taken out; and a block that takes an `UNSUPPORTED` or `CRASH` stop is never `MATCH`, which
  changes no transcript the engine writes today, since it prints its own message on both. Line 4 also names the
  version the open harness implements again (it still said .21 under .22).
- 2026-11-24.22 (2026-11-25): 8.1 adds the tempfile name `S_<digits>.<digits>`. Reason: the open 51WMNS log
  prints `(file <path>/S_<digits>.<digits> not found)` after each of its three `postfile` commands, and the
  engine prints the same note on its own tempfile path, so the three blocks scored `WRONG` on the machine path
  alone. The name is the macOS and Unix spelling of the `St<digits>.<digits>` name 8.1 already lists (census:
  10 such notes in 4 logs, against 15 `St` notes in 7). Nothing else changes: the placeholder applies to output
  lines as before, and the wrap join still applies only to `save` output.
- 2026-11-24.21 (2026-11-25): whether the engine stopped is decided by its process status, and the transcript
  only says where. Reason: under .20 a process killed by a signal (negative status) or ending with any status
  other than 1, 2 or 3 left no stop line and no stop, so a silent row could earn the session-end fallback credit
  meant for a clean end. And on exit 0, a displayed string shaped like a stop line after a new log header was read
  as a stop. Now exit 0 never stops, 1 to 3 keep their meanings, any other status is `CRASH`, and with no status
  the fallback credits nothing. Same change as the release
  branch's .14.5. Open set (34 cases, rescored from the 2026-11-25 20:20 UTC transcripts): 1,072/3,626, no
  row changes.
- 2026-11-24.20 (2026-11-25): the engine's stop is read from the transcript's last line and from its exit code,
  not only from the last block's output. Reason: under .19 a command that opened a log and then failed before
  the next echo left its stop line in output that belongs to no block. The scorer looked for the stop only in the
  last block and knew only exit code 3 without it, so an error or an unsupported stop there could leave the failing
  row `MATCH` and let the session-end fallback treat the run as clean. Same change as the release branch's .14.4. Open set: see the count below.
- 2026-11-24.19 (2026-11-25): output after a session boundary and before the next session's first echo belongs to
  no block. Reason: under .18 those lines joined the previous session's last block, so a log opened inside a loop
  could give that block output it never printed and change what its row, and the session-end fallback for an
  earlier silent command, saw. They are now left out, as lines before a log's first echo always were. Same change as
  the release branch's .14.3.
- 2026-11-24.18 (2026-11-25): the witness rule stays in its recorded session; text corrections in section 1 and the
  lists. The same change is .14.2 on the release line. Reason: .17 used a session boundary to decide whether an
  echo was read, but the witness search in section 2 still ran over the whole case, so the first output of a second
  session could witness a silent command of the first, and the end fallback looked for any matching output in the
  case. Both now look only inside the silent command's session. Text only: section 1 no longer says what the engine
  echoes (it does echo `log` lines), states that the one look past an echo is the last-statement point, and the
  not-counted list says "the scorer reads".
- 2026-11-24.17 (2026-11-25): rule 7 also stops at a session boundary; section 1 states what it measures. The
  same change is .14.1 on the release line (.14 plus this). Reason: the scorer removed the log's header and footer
  blocks before looking for an echo after a statement, so in a log file with two recorded sessions the first echo
  of the second session counted as the next statement of the first, and the first session's last statement could
  be read as plain and earn credit. A header or footer block between an echo and the next one now makes the echo
  unread (.15 may then read it from the do-file). Text only: section 1 said the scorer reads the command; it reads
  the displayed echo, which shows a tab as blanks, and section 2 merges runs of blanks, so it now says that a
  credited row means the displayed command and the output agree, not that the command text was byte-identical.
  The not-counted list now says that a `log` line or setting the scorer cannot read is counted and `NOT_RUN`.
  Count on the open set (34 cases, the transcripts of the 2026-11-25 engine that scored 1,048/3,626 under .16,
  rescored): 1,048/3,626 (unwitnessed 1,089, strict 862), 7 `WRONG`, 59 `AMBIGUOUS`, as under .16. No open log
  holds a second session, so no row changes.
- 2026-11-24.16 (2026-11-25): section 6 sets aside the one output line of a `cd`/`chdir` block when the run
  declared a path map. Reason: after `cd`, the program prints the current directory; under a map that is the
  machine's directory, and the engine will not print an author's path that does not exist where it runs, so the
  line describes the environment, as the clock lines do. Agreed with the held-out scorer's owner with four limits,
  all in the text: declared map only; only a `cd`/`chdir` block with one optional prefix (`pwd` is already
  excluded whole); only a block with exactly one non-blank output line (the open harness requires this of both
  sides); no headline credit, unwitnessed credit as for a silent block. Count on the open set (34 cases, the
  transcripts of the 2026-11-25 engine that scored 1,044/3,626 under .15, rescored): 1 row changes, PXAPMY's `cd` from `WRONG` to a set-aside match.
  Matched 1,044/3,626 unchanged; unwitnessed 1,085 to 1,086; with output 2,370 to 2,369; `WRONG` 8 to 7. No row
  loses credit. The held-out scorer's owner counted 8 such one-line blocks in g1 and none in g2 (from the authors'
  logs); the headline passes no map, so the headline held-out number does not change.
- 2026-11-24.15 (2026-11-25): section 1 reads an echo the log leaves unread from the case's own do-file. Reason:
  under .14, 504 open-set rows had matching output and no credit because the log alone cannot show where the
  do-file's lines ended or which delimiter mode was in force; the case's do-file, pinned by sha256, carries that.
  Agreed with the held-out scorer's owner with four conditions, all in the text: (b) keeps the .11
  rule that the mode is unknown after a nested file once `;` mode has been seen; the .14 last-statement rule does
  not apply to an echo read here; a row with an echo read here needs the same command on both sides; and (d)
  turns the reading off for a case whose counted plain echoes are not all in the do-file in order. (d) leaves out
  `log` lines and the not-counted settings; without that, three cases whose authors closed the log at the prompt
  were off. Count on the open set (32 cases, the same transcripts, engine of 2026-11-25, rescored): matched 524/3,052
  under .14 becomes 1,044/2,988 (unwitnessed 633 to 1,069, strict 347 to 858), `AMBIGUOUS` 504 to 59, `WRONG`
  8 to 8. No row loses credit. 428 `AMBIGUOUS` rows become credited matches, 8 more match without a witness, and
  92 silent matches gain their witness. 60 rows leave the denominator as not counted: comments the log could not
  settle (`*` lines holding a `;`, `///` lines, `*/ … */` lines) and `log close;` in `;` mode. 4 more are now
  read as `runiform()` draws and excluded as volatile (section 6) in one HNPXO1 case. One of the 60
  carried the engine's stop in AZEOHU (`*/ Experiment #1 */`): the engine stops on the do-file's
  `cd` to a placeholder directory, before the authors' log opens, and an unaligned stop falls on the first
  counted row, now the next one. (d) is off for 4 cases: two logs that start with `do` of a file at the prompt, one do-file
  edited after its log (5T2U2K appendix, known), and one log that prints a long echo cut at the line width.

- 2026-11-24.14 (2026-11-25): section 1 does not read an echo with a `;`, nor the last statement of a do-file.
  Reason: .13 let a closing `;` go and checked only that each way of joining an echo's lines gave the same kind of
  command. Two readings can be different commands of the same kind. Under `#delimit ;`, a long `local` on one line
  and the same text broken at the echo width give the same echo, and the second stores one more blank. `local x
  abc;` stores `abc;` in CR mode and `abc` in `;` mode, and a log can open after the directive. Either pair could
  earn credit. With no `;` an echo was not in `;` mode, so each `> ` is a wrap; that argument needs a next do-file
  line, so an echo with no next statement in the log is not read. The join check is kept as a guard that can only
  withhold credit. Count on the open set (21 cases, fresh transcripts): 338/1,541 under .13 becomes 210/1,543
  (unwitnessed 312, strict 208), 0 `WRONG`, 228 `AMBIGUOUS`. No row gains credit. The 128 rows that lose credit
  are all in the two logs of one package written in `;` mode; their output still matches. The 2 new rows are its
  `log close;` lines, which are no longer read as `log` lines. The last-statement rule changes no row: every open
  log ends with `log close`.
- 2026-11-24.13 (2026-11-25): section 1 reads an echo only when every reading of it agrees; the rest is counted and
  never credited. Reason: .9, .10 and .11 each worked out from the echo where the do-file's lines ended and which
  delimiter mode applied, and each was shown to read some echo wrongly in a way that changed the count or the credit
  (in .11: a comment on one side credited against a silent command on the other, and a do-file's last `///`
  comment counted). The echo does not carry that information, and a log can open after a `#delimit ;`, so the
  mode at its start is not known either. .13 removes the reading of line structure, width and mode. An echo is
  plain only when every reading in either mode gives the same command; a row earns credit only when both its echoes
  are plain. Count on the open set (21 cases, fresh transcripts): 523/1,523 under .11 becomes 338/1,541
  (unwitnessed 440), 0 `WRONG`, 100 `AMBIGUOUS`. No row gains credit. Of the 523 rows credited under .11, 338 keep
  it, 87 become `AMBIGUOUS` (mostly regressions continued with `///` and `esttab` lines) and 98 still match but
  lose witnessed credit because the next output-bearing block is now `AMBIGUOUS`. 14 blocks that .11 read as
  comments are counted (11 `AMBIGUOUS`, 3 `NOT_RUN`). Same version, engine: an empty continuation line is echoed as
  `> `, as logs print it; under .13 its echo is counted, and the old `>` showed as one `WRONG` row.
- 2026-11-24.12 (2026-11-25): 8.2 label-only entries. Reason: the open list shows the `xtset`/`tsset` summary in
  two releases (title-case labels in one package, lowercase in three), but its time line holds each data set's year
  range, so no two packages can print equal numbers there and the equal-numbers evidence test could never be met for
  it. A label-only entry now needs a lookahead that fixes the rest of the line and a test showing that a changed
  number still misses. No scorer code changes. Count on the open set (25 cases with the four declaration cases): 0 of
  the 1,529 rows of the 21 earlier cases change; with the three entries in the table the three older-release
  declarations score `MATCH` (headline) instead of `WRONG`, and the newer one stays a strict `MATCH`.
- 2026-11-24.11 (2026-11-25): section 1 uses only the command's own echo, and an ambiguous row earns no
  credit. Reason: .10 took the narrowest wrap width seen anywhere in the log. When the width changed, an earlier
  echo wrapped at another width was split at the wrong places, and a statement the engine ran and printed was read
  as a `*` comment and left the count, without a flag. .10 also let an ambiguous row reach `MATCH`: an empty `;`
  statement whose other reading was a command took headline and strict credit when the next display matched. Only
  the expected side's ambiguity was on the row. And .10 changed the delimiter mode on a `#delimit` it found after
  removing a comment, which the engine treats as an ordinary line and ignores. Now the width comes from the echo's
  own lines, and a reading that leaves `///` or `/*` open at its end is impossible. The mode changes only on a
  directive that starts its line. A commented directive, or a nested do-file after a `;` directive, makes the mode
  unknown and both modes are read. Ambiguity on either side gives class `AMBIGUOUS` with no credit. `#delimit`
  directives are no longer counted, like the other session settings, and a `log` line is not counted
  whatever its `capture`, `quietly` or `noisily` prefixes (.10 left out `log` and `capture log` only, and the
  held-out scorer read the text more widely). Count on the open set: 0 rows change, and no block is ambiguous. The
  same 1,529 rows keep their class, strict flag, exclusion and credit, both on the engine of this release (1,523
  commands, 523 matched, 0 `WRONG`) and on the current development engine (748 matched, 2 `WRONG`).
- 2026-11-25 text correction, no change of version or behaviour: section 8.1 said `<alnum>` where both
  implementations read letters, digits and underscores; engine temp names can contain `_`. Reported by the held-out
  scorer's owner on engine transcripts (one `save` row differed); the text now says `<word>`.
- 2026-11-24.10 (2026-11-25): section 1 reads each command as it runs, from the echo's line structure. Reason: .9
  decided where a physical line ends by whether the text before `> ` ended in `///`. A `///` followed by comment
  text (`/// a description`, then `save x` on the next line) and a line comment followed by a statement under
  `#delimit ;` were read as one wrapped comment, so an executed command and its output left the count. .9 also
  checked the `*` comment on the raw echo (`/* before */ * note` counted), counted an empty `;` statement, and
  put a blank where a same-line block comment had been (`s/* x */ave` was not a `save`). Now a new physical line
  is possible only after `///`, under `#delimit ;` or inside an open block comment, and the echoed line's length
  decides between a wrap and a new line; where it cannot, both readings are taken and a disagreement makes the
  block `echo_ambiguous` (counted, not excluded, not joined). Same version: the open harness no longer marks line
  boundaries with a character inside the text (.9 used U+001F and removed it from output, so `A<U+001F>B` matched
  `AB`). Count on the open set: 0 rows change (1,523 commands, 523 matched, 0 `WRONG`, the same 1,529 rows with
  the same class, strict flag, exclusion and credit as under .9); no open block is ambiguous.
- 2026-11-24.9 (2026-11-25): one comment-aware reading of each command (section 1) now decides what counts
  and what kind of command it is, for the denominator, the not-counted and volatile lists, and the 8.1 `save`
  condition. Reason: .8 used two readings. Its comment check stripped only the first `/* */` pair, so a nested
  comment (`/* a /* b */ c */`) or a block comment followed by `//` counted as a command; and its `save` check read
  the raw echo, so `/* note */ save x` was not a `save` and its wrapped note scored `WRONG` against an equivalent
  one-line note. Count on the open set: 0 rows change (1,523 commands, 523 matched, 0 `WRONG`, the same 1,529 rows
  with the same class, strict flag and exclusion as under .8); no open log has a comment before a `save`.
- 2026-11-24.8 (2026-11-25): 8.1 join limited to the output of a `save` command, and the longer of the two
  continuation lengths wins. Reason: under .7 a `display` that printed two lines shaped like a save note was joined
  and scored a strict match against a one-line transcript; and a note split before `saved` and before
  `as .dta format` was cut after the shorter complete note, so an equivalent note scored `WRONG`. Count on the open
  set: 0 blocks change; all 7 tempfile `save` notes are top-level `save` commands and keep their .7 result.
  Same version, an implementation fix with no rule change: the open harness now leaves lines that hold only
  `/* */` comments out of the count, as section 1 already said. Before this it counted them: on the open set,
  28 rows, 9 of them credited, so open scores labelled .5 to .7 overstate both counts by those rows (1,551 -> 1,523
  commands, 532 -> 523 matched). Section 1 now also says in words that a line with code next to a closed comment
  counts: 28 such open rows stay counted, 12 with code after a comment and 16 with code before one (count corrected
  on 2026-11-25 from "12"; the rows were always 28, only the text was wrong).
- 2026-11-24.7 (2026-11-25): 8.1 join narrowed to the two complete save notes. Reason: the .6 condition joined any
  four-space line after any line carrying a tempfile path, so a separate result printed after a path (for example by
  `display`) could be merged into it and a wrong transcript scored as a strict match. The three save blocks that .6
  was added for still match under .7.
- 2026-11-24.6 (2026-11-25): 8.1 joins the four-space continuation lines of a note that carries a tempfile path.
  Reason: in the open set the authors' tempfile notes wrap (`file … saved` / `as .dta format`, `(file … not` /
  `found)`) because their path is about 70 characters long; any other machine's path wraps elsewhere or not at all,
  so no engine could match these lines line by line. Count: 3 `WRONG` blocks in 2 open cases (HNPXO1 08 and 09) under
  .5, all tempfile `save`; 7 tempfile `save` notes in open logs are affected. The engine change that goes with it (the
  `as .dta format` suffix and the `not found` note) is a separate engine fix, not a rule.
- 2026-11-25 (no rule change, version stays .5): text corrections only. 8.2 now describes the wording-table test as
  it runs (inserted-digit variants, the text-only entry); 8.3 says which scorer reports `wrong_blocks_numbers_equal`;
  the .4 entry's table count is 94, the count in the cited logs. The table's evidence column and header were corrected
  the same way. Table SHA-256 `37892d2eb156102e49d70ebf8ffff6e0c388bd5dd7e166a7dfb83e840fbbd575`.
- 2026-11-24.5 (2026-11-25): wording-table entry `save-saved-as-dta` removed. Reason: on re-reading the evidence,
  `file X saved as .dta format` appears only when the saved name has no `.dta` extension (a tempfile), so the suffix
  follows the file extension, not the Stata release; the entry hid a real engine difference. An engine that prints
  `saved` for a name without `.dta` is now a miss. The table's header was rewritten for publication. Table SHA-256
  `93e4aeba7256dc3a40b6db8813d11b8bc451f38e9957ec6cd723cdd43e93ca23`.
- 2026-11-24.4 (2026-11-25): wording-table entry `coef-table-titles-t` and the fixed-template clarification in 8.2.
  Evidence: the old title row (`Coef.   Std. Err. ... [95% Conf. Interval]`, 218 tables in the open-list packages
  3EDO2Y and 27102) against the new one (`Coefficient  std. err. ... [95% conf. interval]`, 94 tables in the 12
  HNPXO1 analysis logs, `02_table2_baseline` to `13_figure4_parallel_trends`; an earlier text said 282, which no
  inventory we hold supports),
  equal in every number. That both commands print the title through the same routine is an inference, not tested.
- 2026-11-24.3 (2026-11-25): section 8 (tempfile placeholder, wording table, numbers-equal count). The open harness
  reads the table and prints its hash. Not ported yet: the `wrong_blocks_numbers_equal` count (8.3). Effect on the
  open set when adopted: R7RYIV's 4 wording misses became matches. Session width: the open harness passes
  `--linesize` read off the expected log.
- 2026-11-24.2: integers exact; decimals within one printed unit with the same number of decimals, `APPROX`
  counted; witness rule; failure classes; stop rule; clock and RNG exclusions; transcript as the record; package
  bootstrap interval. Reason: the `.1` integer tolerance passed wrong counts, and `.1` could not tell a wrong
  number from a command that never ran. HNPXO1 `15_figure_a1` scores 6/6 under both versions (strict layout also 6/6).
- 2026-11-24.1: first version.
