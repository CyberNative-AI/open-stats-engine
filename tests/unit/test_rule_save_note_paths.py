"""Rules 8.9 (.41): a save note on the authors' own path, wrapped or not.

Invented paths and notes only. The authors' log shows their absolute path, wrapped over continuation lines indented four
spaces; the engine prints the note on one line with the path it wrote to, below its run directory."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "harness"))
import logmatch as L  # noqa: E402

CWD = "/tmp/run/case"
AUTH = "/data/someone/Shared Folder/a long project name/replication files"
WIN = "D:\\Work Area\\a long project name\\replication files"
REL = "results/Built data/panel.dta"


def _log(*blocks):
    out = []
    for cmd, lines in blocks:
        out.append(". " + cmd)
        out.extend(lines)
        out.append("")
    out += [". count", "  10", "", ". log close", ""]
    return "\n".join(out)


def _wrap(note, cuts):
    """Split `note` at the given space-separated pieces: the authors' log wraps at a space and indents 4."""
    lines, rest = [], note
    for cut in cuts:
        k = rest.index(cut)
        lines.append(rest[:k].rstrip())
        rest = rest[k:]
    return [lines[0]] + ["    " + x for x in lines[1:] + [rest]] if lines else [rest]


def _author_notes(root=AUTH, rel=REL, sep="/", missing=True):
    name = root + sep + rel.replace("/", sep)
    out = []
    if missing:
        out += _wrap(f"(file {name} not found)", ["a long", "data" + sep + "panel"])
    out += _wrap(f"file {name} saved", ["a long", "data" + sep + "panel"])
    return out


def _row(exp_out, act_out, cmd='save "$out/panel.dta", replace', run_cwd=CWD, act_cmd=None):
    rows = L.match_logs(_log(("use x", []), (cmd, exp_out)), _log(("use x", []), (act_cmd or cmd, act_out)),
                        exit_code=0, run_cwd=run_cwd)
    return next(r for r in rows if r["cmd"].startswith(cmd.split(" ")[0]) and r["cmd"] != "use x")


def test_fixture_wraps_like_the_authors_log():
    a = _author_notes()
    assert len(a) == 6 and all(x.startswith("    ") for x in (a[1], a[2], a[4], a[5]))
    assert a[2] == "    data/panel.dta not found)" and a[5] == "    data/panel.dta saved"


def test_wrapped_missing_file_and_saved_match_the_engine_note():
    r = _row(_author_notes(), [f"file {CWD}/{REL} saved"])
    assert r["cls"] == "MATCH" and r["ok"] and r["strict"]


def test_engine_also_prints_the_missing_file_line():
    act = [f"(file {CWD}/{REL} not found)", f"file {CWD}/{REL} saved"]
    assert _row(_author_notes(missing=False), act)["cls"] == "MATCH"
    assert _row(_author_notes(), act)["cls"] == "MATCH"


def test_unwrapped_author_path_matches_too():
    r = _row([f"file {AUTH}/{REL} saved"], [f"file {CWD}/{REL} saved"])
    assert r["cls"] == "MATCH" and r["strict"]


def test_windows_author_path():
    r = _row(_author_notes(root=WIN, sep="\\"), [f"file {CWD}/{REL} saved"])
    assert r["cls"] == "MATCH"


def test_abbreviation_and_capture_prefix():
    for cmd in ('sa "$out/panel.dta", replace', 'capture save "$out/panel.dta", replace'):
        assert _row(_author_notes(), [f"file {CWD}/{REL} saved"], cmd=cmd)["cls"] == "MATCH"


def test_without_a_run_directory_nothing_is_credited():
    assert _row(_author_notes(), [f"file {CWD}/{REL} saved"], run_cwd=None)["cls"] == "WRONG"


def test_other_folder_or_file_name_stays_wrong():
    for rel in ("results/Built data/panel2.dta", "results/Other data/panel.dta", "results/built data/panel.dta",
                "Built data/panel.dta/x", "panel.dta/results/Built data"):
        assert _row(_author_notes(), [f"file {CWD}/{rel} saved"])["cls"] == "WRONG", rel


def test_engine_path_needs_every_component_below_the_run_directory():
    # Below the run directory the engine has one more folder than the authors' path ends with.
    assert _row(_author_notes(), [f"file {CWD}/extra/{REL} saved"])["cls"] == "WRONG"
    # Engine path outside the run directory, or a sibling whose name starts like it.
    assert _row(_author_notes(), [f"file /tmp/run/{REL} saved"])["cls"] == "WRONG"
    assert _row(_author_notes(), [f"file {CWD}x/{REL} saved"])["cls"] == "WRONG"


def test_known_weakness_a_left_out_leading_folder_is_credited():
    # Stated in the rules' known weaknesses (.41): the authors' root is not in their log, so an engine save one folder
    # higher than the authors' (here without `results/`) still matches on the folders it did print. Tightening 8.9
    # changes this test and that paragraph together.
    assert _row(_author_notes(), [f"file {CWD}/Built data/panel.dta saved"])["cls"] == "MATCH"


def test_author_path_must_be_longer_than_the_engine_part():
    assert _row([f"file /{REL} saved"], [f"file {CWD}/{REL} saved"])["cls"] == "WRONG"


def test_relative_name_on_either_side_stays_exact():
    assert _row(_author_notes(), [f"file {REL} saved"])["cls"] == "WRONG"
    assert _row([f"file {REL} saved"], [f"file {CWD}/{REL} saved"])["cls"] == "WRONG"


def test_other_note_text_still_compared():
    for act in (f"(file {CWD}/{REL} saved)", f"file {CWD}/{REL} saved as Stata format",
                f"file {CWD}/{REL}  saved", f"file {CWD}/{REL} saved."):
        assert _row(_author_notes(), [act])["cls"] == "WRONG", act


def test_missing_write_note_or_extra_line_stays_wrong():
    assert _row(_author_notes(), [f"(file {CWD}/{REL} not found)"])["cls"] == "WRONG"
    assert _row(_author_notes(), [f"file {CWD}/{REL} saved", "  12"])["cls"] == "WRONG"


def test_continuation_must_be_exactly_four_spaces_and_at_most_two_lines():
    a = _author_notes(missing=False)
    five = [a[0], " " + a[1], a[2]]
    assert _row(five, [f"file {CWD}/{REL} saved"])["cls"] == "WRONG"
    three = _wrap(f"file {AUTH}/{REL} saved", ["Folder", "a long", "data/panel"])
    assert len(three) == 4 and _row(three, [f"file {CWD}/{REL} saved"])["cls"] == "WRONG"


def test_dta_format_note_on_a_plain_path_is_not_joined():
    a = _wrap(f"file {AUTH}/{REL} saved as .dta format", ["a long", "data/panel"])
    assert L.join_path_notes(a) == a
    assert _row(a, [f"file {CWD}/{REL} saved as .dta format"])["cls"] == "WRONG"


def test_other_command_output_is_never_joined_or_renamed():
    cmd = 'graph export "$out/fig one.pdf", replace'
    a = _wrap(f"file {AUTH}/results/fig one.pdf saved as PDF format", ["a long", "one.pdf"])
    assert _row(a, [f"file {CWD}/results/fig one.pdf saved as PDF format"], cmd=cmd)["cls"] == "WRONG"
    one = [f"file {AUTH}/results/fig one.pdf saved as PDF format"]
    assert _row(one, [f"file {CWD}/results/fig one.pdf saved as PDF format"], cmd=cmd)["cls"] == "WRONG"
    di = 'display "file a"'
    assert _row(_author_notes(), [f"file {CWD}/{REL} saved"], cmd=di)["cls"] == "WRONG"


def test_unread_echo_is_not_joined():
    cmd = '/* keep */ save "$out/panel.dta", replace'
    r = _row(_author_notes(), [f"file {CWD}/{REL} saved"], cmd=cmd)
    assert r["cls"] != "MATCH"


def test_join_path_notes_shapes():
    j = L.join_path_notes
    assert j(["(file /a b/c", "    d.dta not found)"]) == ["(file /a b/c d.dta not found)"]
    assert j(["(note: file /a b/c", "    d.dta not found)"]) == ["(note: file /a b/c d.dta not found)"]
    assert j(["(output written to /a b/c", "    d.txt)"]) == ["(output written to /a b/c d.txt)"]
    assert j(["(file /a b/c", "    d.csv written in CSV format)"]) == ["(file /a b/c d.csv written in CSV format)"]
    assert j(["file /a b/c d.x saved", "    as Excel format"]) == ["file /a b/c d.x saved as Excel format"]
    # the longer complete note wins
    assert j(["file /a b/c", "    d.x saved", "    as Excel format"]) == ["file /a b/c d.x saved as Excel format"]
    # relative NAME, a non-note continuation, or no continuation: unchanged
    for keep in (["file a b/c", "    d.x saved"], ["file /a b/c d.x saved", "    12.5"], ["file /a b/c d.x saved"],
                 ["(file /a b/c", "    d.dta not found", "    )x"], ["  file /a b/c", "    d.x saved"]):
        assert j(keep) == keep, keep


def test_tempfile_join_of_8_1_unchanged():
    t = ["file /var/tmp/xy/St00012.000004", "    saved as .dta format"]
    assert L.clean_out(t, "save `t'") == ["file /var/tmp/xy/St00012.000004 saved as .dta format"]


def test_save_note_names_leaves_other_lines():
    eo = [f"file {AUTH}/{REL} saved", "  1.5"]
    ao = [f"file {CWD}/{REL} saved", "  1.5"]
    e2, a2 = L.save_note_names(eo, ao, CWD)
    assert e2 == a2 == [f"file <RUNDIR>/{REL} saved", "  1.5"]
    assert L.save_note_names(eo, ao[:1], CWD) == (eo, ao[:1])


def test_other_command_wrap_is_not_joined_even_with_the_same_name():
    # Same absolute NAME on both sides: only the join could credit it, and the join is for save output alone.
    cmd = 'graph export "/x y/fig one.pdf", replace'
    a = _wrap("file /x y/fig one.pdf saved as PDF format", ["one.pdf"])
    assert len(a) == 2 and _row(a, ["file /x y/fig one.pdf saved as PDF format"], cmd=cmd)["cls"] == "WRONG"
    s = 'save "/x y/one.dta", replace'
    assert _row(_wrap("file /x y/one.dta saved", ["y/one.dta"]), ["file /x y/one.dta saved"], cmd=s)["cls"] == "MATCH"


def test_an_indented_line_is_not_a_note():
    assert _row([f"  file {AUTH}/{REL} saved"], [f"  file {CWD}/{REL} saved"])["cls"] == "WRONG"
