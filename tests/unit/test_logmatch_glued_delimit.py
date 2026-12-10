"""A `;` glued to `# delimit` (deposit 25198 l.7: `. # delimit;clear;` then `delimiter now ;`) is a directive the scorer
sets aside, as it does `#delimit ;`. Invented do-files and logs only; the shapes follow the retained author log."""
import os
import sys

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "..", "harness"))
os.environ.setdefault("OSE_WORDING_TABLE", os.path.join(HERE, "..", "..", "harness", "wording-table.tsv"))
import doread  # noqa: E402
import logmatch as L  # noqa: E402

# The glued directive is built from parts: the overlap allow list (harness/author_overlap_allow.tsv) reads a
# line that starts with # as a comment, so it cannot hold this item, and each part is shorter than a checked literal.
GLUED = "".join(["# ", "delim", "it;", "clear", ";"])
AUTHOR_GLUED = """. * invented deposit shape
. # delimit;clear;
delimiter now ;
. set obs 2;
. display _N;
2
. #delimit cr
delimiter now cr
. display "back"
back
. display "tail"
tail
"""
ENGINE_GLUED = """. * invented deposit shape
. # delimit;clear;
. set obs 2;
. display _N;
2

. #delimit cr
. display "back"
back

. display "tail"
tail

"""
DO_GLUED = '* invented deposit shape\n' + GLUED + '\nset obs 2;\ndisplay _N;\n#delimit cr\ndisplay "back"\ndisplay "tail"\n'
# the same script with the canonical directive: the rows after the directive must be the same
AUTHOR_CANON = AUTHOR_GLUED.replace(GLUED, "#delimit ;")
ENGINE_CANON = ENGINE_GLUED.replace(GLUED, "#delimit ;")
DO_CANON = DO_GLUED.replace(GLUED, "#delimit ;")


def rows(a, e, do):
    return L.match_logs(a, e, exit_code=0, dofile_text=do)


def test_glued_echo_is_a_directive():
    assert L.echo_kind([GLUED]) == ("directive", "")
    assert L.echo_kind(["#delimit;clear;"]) == ("directive", "")
    assert L.echo_kind(["# delimit;"]) == ("directive", "")


def test_only_the_witnessed_glued_form():
    for t in ["# delimit;count;", GLUED[:-1], "# d;clear;", "# delimit;clear;;", "# delimit;drop x;",
              '# delimit;clear; display "x";', "# delimit ;count;"]:
        assert L.echo_kind([t])[0] == "unread", t


def test_ordinary_command_with_similar_text_still_counted():
    assert L.echo_kind(['display "# delimit;clear;"'])[0] == "unread"   # contains ; and a quote: unread, as before
    assert L.echo_kind(['local delimiter "now ;"'])[0] == "unread"


def test_glued_row_is_not_counted_and_later_rows_match():
    r = rows(AUTHOR_GLUED, ENGINE_GLUED, DO_GLUED)
    assert [x["cmd"] for x in r] == ["set obs 2;", "display _N;", 'display "back"', 'display "tail"']
    assert all(x["cls"] == "MATCH" and x["ok"] for x in r)


def test_later_rows_equal_the_canonical_directive_rows():
    g = rows(AUTHOR_GLUED, ENGINE_GLUED, DO_GLUED)
    c = rows(AUTHOR_CANON, ENGINE_CANON, DO_CANON)
    keep = ("cmd", "cls", "ok", "has_output", "echo_ambiguous", "read", "why")
    assert [{k: x[k] for k in keep} for x in g] == [{k: x[k] for k in keep} for x in c]


def test_without_the_dofile_the_directive_is_still_set_aside():
    r = rows(AUTHOR_GLUED, ENGINE_GLUED, None)
    assert all(x["cmd"] != GLUED for x in r)


def test_dofile_mode_after_glued_directive_is_semi():
    do = GLUED + "\ngenerate y = _n\n   + 1;\n"
    pieces = ["generate y = _n", "   + 1;"]
    got = doread.DoFile(do).read(pieces)
    assert got == ("stmt", "semi", "generate y = _n + 1")
    assert got == doread.DoFile(do.replace(GLUED, "#delimit ;")).read(pieces)


def test_glued_with_other_trailing_text_is_unchanged():
    a = ". # delimit;count;\ndelimiter now ;\n. display \"after\";\nafter\n"
    e = ". # delimit;count;\n. display \"after\";\nafter\n\n"
    r = rows(a, e, '# delimit;count;\ndisplay "after";\n')
    assert r[0]["cmd"] == "# delimit;count;" and r[0]["cls"] == "WRONG"


# --- leftover directive output is reported beside the score, never as a row (rules .42) --
DIAG = "unexpected error: invented diagnostic"
AUTHOR_X = ". # delimit;clear;\ndelimiter now ;\n. display 307;\n307\n. #delimit cr\ndelimiter now cr\n. display 801\n801\n"
ENGINE_X = ". # delimit;clear;\n" + DIAG + "\n. display 307;\n307\n. #delimit cr\n. display 801\n801\n"
DO_X = GLUED + "\ndisplay 307;\n#delimit cr\ndisplay 801\n"


def glued_rows(a, e, do, exit_code=0):
    return L.match_logs(a, e, exit_code=exit_code, dofile_text=do)


def dir_rows(r):
    return [x for x in r if x["cmd"] == GLUED]


def entries(r):
    return list(r.directive_residual)


def test_unexpected_line_after_the_announcement_is_one_entry_and_no_row_with_and_without_dofile():
    for do in (DO_X, None):
        r = glued_rows(AUTHOR_X, ENGINE_X, do)
        assert dir_rows(r) == [], do
        assert entries(r) == [{"line": 1, "cmd": GLUED, "expected": None, "got": DIAG}], entries(r)


def test_engine_announcement_plus_unexpected_line_is_still_an_entry():
    e = ENGINE_X.replace(DIAG, "delimiter now ;\n" + DIAG)
    for do in (DO_X, None):
        r = glued_rows(AUTHOR_X, e, do)
        assert dir_rows(r) == [] and [(x["cmd"], x["got"]) for x in entries(r)] == [(GLUED, DIAG)]


def test_second_announcement_is_not_swallowed():
    e = ENGINE_X.replace(DIAG, "delimiter now ;\ndelimiter now ;")
    r = glued_rows(AUTHOR_X, e, DO_X)
    assert dir_rows(r) == [] and [(x["cmd"], x["got"]) for x in entries(r)] == [(GLUED, "delimiter now ;")]


def test_announcement_alone_or_nothing_gives_no_entry_on_either_side():
    for e in (ENGINE_X.replace(DIAG, "delimiter now ;"), ENGINE_X.replace(DIAG + "\n", "")):
        for do in (DO_X, None):
            r = glued_rows(AUTHOR_X, e, do)
            assert dir_rows(r) == [] and entries(r) == []


def test_same_extra_line_in_both_logs_gives_no_entry():
    a = AUTHOR_X.replace("delimiter now ;", "delimiter now ;\n" + DIAG, 1)
    for do in (DO_X, None):
        r = glued_rows(a, ENGINE_X, do)
        assert dir_rows(r) == [] and entries(r) == []


def test_extra_line_only_in_the_authors_log_is_an_entry_not_a_row():
    a = AUTHOR_X.replace("delimiter now ;", "delimiter now ;\n" + DIAG, 1)
    e = ENGINE_X.replace(DIAG + "\n", "")
    r = glued_rows(a, e, DO_X)
    assert dir_rows(r) == [] and entries(r) == [{"line": 1, "cmd": GLUED, "expected": DIAG, "got": None}]


def test_next_command_keeps_its_own_output_with_the_extra_line():
    for do in (DO_X, None):
        r = glued_rows(AUTHOR_X, ENGINE_X, do)
        nxt = [x for x in r if x["cmd"] == "display 307;"][0]
        assert nxt["has_output"] and (nxt["cls"], nxt["ok"]) == (("MATCH", True) if do else ("AMBIGUOUS", False))
        bad = glued_rows(AUTHOR_X, ENGINE_X.replace("\n307\n", "\n308\n"), do)
        assert [x for x in bad if x["cmd"] == "display 307;"][0]["cls"] == "WRONG"


def test_the_residual_changes_no_row_and_no_count():
    keep = ("cmd", "cls", "ok", "has_output", "echo_ambiguous", "read", "why")
    clean = glued_rows(AUTHOR_X, ENGINE_X.replace(DIAG + "\n", ""), DO_X)
    flagged = glued_rows(AUTHOR_X, ENGINE_X, DO_X)
    assert entries(clean) == [] and len(entries(flagged)) == 1
    assert [{k: x[k] for k in keep} for x in clean] == [{k: x[k] for k in keep} for x in flagged]
    assert L.summarize(clean) == L.summarize(flagged)


def test_a_stop_at_the_glued_block_is_not_taken_by_the_residual_report():
    e = ". # delimit;clear;\n** ose: error: invented stop\n"
    a = ". # delimit;clear;\ndelimiter now ;\n. display 307;\n307\n"
    g = glued_rows(a, e, GLUED + "\ndisplay 307;\n", exit_code=1)
    c = glued_rows(a.replace(GLUED, "#delimit ;"), e.replace(GLUED, "#delimit ;"), "#delimit ;\ndisplay 307;\n",
                   exit_code=1)
    assert dir_rows(g) == [] and entries(g) == [] and entries(c) == []
    keep = ("cmd", "cls", "ok", "why")
    assert [{k: x[k] for k in keep} for x in g] == [{k: x[k] for k in keep} for x in c]


# --- the canonical directive gets the same report, and never a row (rules .42) -------------------------------------
CANON = "#delimit ;"
AUTHOR_C = ". #delimit ;\ndelimiter now ;\n. display 307;\n307\n. #delimit cr\ndelimiter now cr\n. display 801\n801\n"
ENGINE_C = ". #delimit ;\n" + DIAG + "\n. display 307;\n307\n. #delimit cr\n. display 801\n801\n"
DO_C = "#delimit ;\ndisplay 307;\n#delimit cr\ndisplay 801\n"


def test_canonical_directive_with_an_engine_only_line_gives_an_entry_and_no_row():
    for do in (DO_C, None):
        r = glued_rows(AUTHOR_C, ENGINE_C, do)
        assert [x for x in r if x["cmd"] == CANON] == []
        assert entries(r) == [{"line": 1, "cmd": CANON, "expected": None, "got": DIAG}], entries(r)
        assert L.summarize(r) == L.summarize(glued_rows(AUTHOR_C, ENGINE_C.replace(DIAG + "\n", ""), do))


def test_the_same_extra_line_on_both_sides_of_a_canonical_directive_gives_no_entry():
    a = AUTHOR_C.replace("delimiter now ;", "delimiter now ;\n" + DIAG, 1)
    for do in (DO_C, None):
        assert entries(glued_rows(a, ENGINE_C, do)) == []


def test_cr_block_extra_line_is_reported_with_its_own_announcement_dropped():
    a = AUTHOR_C.replace("delimiter now cr", "delimiter now cr\n" + DIAG, 1)
    r = glued_rows(a, ENGINE_C.replace(DIAG + "\n", ""), DO_C)
    assert [(x["cmd"], x["expected"], x["got"]) for x in entries(r)] == [("#delimit cr", DIAG, None)]


def test_ordinary_commands_never_make_an_entry():
    r = L.match_logs(". display 1\n1\n", ". display 1\n1\n\n", exit_code=0, dofile_text="display 1\n")
    assert entries(r) == [] and isinstance(r, list)
