import os
from pathlib import Path

import numpy as np
import pytest

from test_core import run
from ose.dataset import Dataset, Variable
from ose.dta import write_dta
from ose.commands.summ import summary_name
from ose.errors import Unsupported


def test_names_at_and_around_the_column_width(tmp_path):
    script = """set obs 2
generate x = _n
generate abcdefghijkl = _n
generate mnopqrstuvwxy = _n
generate surveyresponse = _n
summarize
"""
    result, output = run(script, tmp_path)
    cells = [line.split("|")[0].strip() for line in output.splitlines() if "|" in line]
    assert cells == ["Variable", "x", "abcdefghijkl", "mnopqrstuv~y", "surveyresp~e"]
    assert result.r["mean"] == 1.5
    assert result.r["N"] == 2


@pytest.mark.parametrize(("last_part", "expected"), [
    ("ByZ", "abcdefghi~xZ"),
    ("BqZ", "abcdefgh~AqZ"),
])
def test_unselected_dataset_columns_can_force_a_longer_suffix(tmp_path, last_part, expected):
    first = "abcdefghijAqZ" if last_part == "BqZ" else "abcdefghijAxZ"
    _, output = run(f"""set obs 2
generate {first} = _n
generate abcdefghij{last_part} = _n
summarize {first}
""", tmp_path)
    assert f"{expected} |" in output


# The shapes of ten author labels from admitted open logs (UYWSDC, 93GQFW, G1UYL0, K9JONG; three 93GQFW names are
# replaced by invented names with the same tail): a numeric tail of two or more digits, with or without one letter
# after it, stays whole whether or not a column shares the ten-character head.
WITNESSED_TAILS = [
    ("mvhshbontmt100_u005x", "mvhshbo~005x"),
    ("mvhshbontmt100", "mvhshbon~100"),
    ("mvjnhxqjsmnzsEG_u005x", "mvjnhxq~005x"),
    ("mvhxqjbydxhxgd_u005x", "mvhxqjb~005x"),
    ("Hospitalvisitsunder5per10", "Hospitalv~10"),
    ("Hospitalvisitsinfantper100", "Hospital~100"),
    ("Schoolenrolmentratioat190", "Schoolen~190"),
    ("w1_jyz01_mleydi00", "w1_jyz01_~00"),
    ("ph_byc_hqdx10", "ph_byc_hq~10"),
    ("ph_dlz_hqdx10", "ph_dlz_hq~10"),
]
LINE_220_SIBLINGS = ["mvhshbontmt100_u005x", "mvhshbontmt100", "mvjnhxqjsmnzsEG_u005x", "mvjnhxqjsmnzsEG",
                     "mvhxqjbydxhxgd_u005x", "mvhxqjbydxhxgd"]


@pytest.mark.parametrize(("name", "label"), WITNESSED_TAILS)
def test_witnessed_numeric_tails_print_whole_alone_in_the_dataset(name, label):
    assert summary_name(name, [name]) == label


def test_line_220_siblings_print_the_author_labels():
    labels = [summary_name(name, LINE_220_SIBLINGS) for name in LINE_220_SIBLINGS]
    assert labels == ["mvhshbo~005x", "mvhshbon~100", "mvjnhxq~005x", "mvjnhxqjsm~G",
                      "mvhxqjb~005x", "mvhxqjbydx~d"]


@pytest.mark.parametrize(("others", "label"), [
    (["grainyieldrate100"], "grainyi~005e"),     # a sibling shares the ten-character head
    ([], "grainyi~005e"),                        # the sibling is gone: same label
])
def test_numeric_tail_does_not_depend_on_a_shared_head(others, label):
    name = "grainyieldrate100_w005e"
    assert summary_name(name, [name, *others]) == label


@pytest.mark.parametrize("name", [
    "exportspercapitafixed2015US",  # inner run followed by two letters: not a numeric tail
    "lnpopulationdensityx7",        # one-digit run
    "lnpopulationdensity7e",        # one digit and a letter
    "populationshareatage10ab",     # digit run and two letters, short enough to fit the witnessed length
    "wealthindexquintile_2015e5",   # two separate runs, final run one digit
])
def test_unwitnessed_tails_keep_the_landed_label(name):
    base = name[:10] + "~" + name[-1]
    assert summary_name(name, [name]) == base


@pytest.mark.parametrize("name", ["wealthindexquintilex12345", "wealthindexquintile2019a"])
def test_numeric_tail_longer_than_the_witnessed_four_refuses(name):
    # neither the landed ~5 nor the whole tail has a witness, so no label is printed
    with pytest.raises(Unsupported, match="longer than 4 characters"):
        summary_name(name, [name])


@pytest.mark.parametrize("width", [12, 8])
def test_ranksum_refuses_a_numeric_tail_it_has_no_witness_for(width):
    with pytest.raises(Unsupported, match="ranksum: .*numeric tail"):
        summary_name("treatgroup2019", ["treatgroup2019"], width, "ranksum")
    assert summary_name("Disagreement_Condition", ["Disagreement_Condition"], width, "ranksum").endswith("~n")


def test_numeric_tail_still_refuses_what_the_landed_rule_refuses():
    # a colliding column short enough to print whole stops the search before the tail is reached
    names = ["abcdefghijklm100", "abcdefghij0"]
    with pytest.raises(Unsupported, match="cannot abbreviate"):
        summary_name(names[0], names)


def test_numeric_tail_collision_extends_the_suffix_as_before():
    names = ["abcdefghijklm100", "abcdefghixyzm100"]
    assert summary_name(names[0], names) == "abcdef~lm100"


def test_summarize_prints_the_numeric_tail_label(tmp_path):
    _, output = run("""set obs 2
generate mvhshbontmt100 = _n
generate mvhshbontmt100_u005x = _n
summarize
""", tmp_path)
    cells = [line.split("|")[0].strip() for line in output.splitlines() if "|" in line]
    assert cells == ["Variable", "mvhshbon~100", "mvhshbo~005x"]


def test_names_pad_by_display_columns_and_refuse_long_non_ascii(tmp_path):
    columns = [Variable(name, "double", np.array([1.0, 2.0]))
               for name in ("measurements海", "readings南岸")]
    write_dta(Dataset(columns), str(tmp_path / "readings.dta"))
    _, output = run("use readings\nsummarize readings南岸\n", tmp_path)
    assert "readings南岸 |" in output
    assert "  readings南岸 |" not in output
    with pytest.raises(Unsupported, match="non-ASCII"):
        run("use readings\nsummarize\n", tmp_path)


def test_format_option_is_refused(tmp_path):
    with pytest.raises(Unsupported, match="format"):
        run("set obs 2\ngenerate x = _n\nsummarize x, format\n", tmp_path)


@pytest.mark.parametrize(("first", "second"), [
    ("abcdefghijAqrstuvwxyz", "abcdefghijBqrstuvwxyz"),
    ("abcdefghijAxZ", "abcdefghijZ"),
])
def test_unresolved_abbreviation_is_unsupported(tmp_path, first, second):
    setup = f"set obs 2\ngenerate {first} = _n\ngenerate {second} = _n\n"
    with pytest.raises(Unsupported, match="cannot abbreviate"):
        run(setup + f"summarize {first}\n", tmp_path)
    result, _ = run(setup + f"summarize {first}, meanonly\n", tmp_path)
    assert result.r["mean"] == 1.5


@pytest.mark.parametrize(("option", "rules"), [("", 2), (", separator(0)", 1), (", sep(2)", 3)])
def test_summary_row_separators(tmp_path, option, rules):
    setup = "set obs 2\n" + "".join(f"generate a{i} = _n\n" for i in range(6))
    _, output = run(setup + f"summarize{option}\n", tmp_path)
    assert output.count("-------------+" + "-" * 57) == rules


@pytest.mark.skipif(not os.environ.get("OSE_CHECK_PUBLISHED_SUMMARIZE"), reason="uses open archive inputs")
def test_published_appendix_summary(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[2]
    monkeypatch.syspath_prepend(str(root / "harness"))
    import cases
    from run import run_case

    if "OSE_CACHE" not in os.environ:
        monkeypatch.setattr(cases, "CACHE", str(tmp_path / "source"))
    case = cases.load(root / "tests/cases/open/dv-5T2U2K-Replication_Appendix.json")
    result = run_case(case, str(tmp_path / "work"))
    records = [row for row in result["commands"] if row["cmd"].startswith("sum ")]
    assert len(records) == 1
    # The command spans a /// line, so rules .13+ leave its echo unread (AMBIGUOUS) whatever the
    # table says. Compare the table itself: header, 16 rows, four abbreviated names, three rules.
    assert records[0]["cls"] in ("MATCH", "AMBIGUOUS"), records[0]

    def block(text):
        lines = [line.rstrip() for line in text.splitlines()]
        start = lines.index("    Variable |        Obs        Mean    Std. dev.       Min        Max")
        end = lines.index("", start)
        return lines[start:end]

    transcript = (tmp_path / "work" / (case["id"] + ".transcript.log")).read_text(errors="replace")
    expected = block(cases.expected_text(case))
    assert len(expected) == 21 and sum("~" in line for line in expected) == 4
    assert block(transcript) == expected
