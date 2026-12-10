"""`list` with its output shown: table mode, one row per observation, no options.

The layout was read from open-list logs (see docs/estimators/list.md). Every value below is invented; the
byte-for-byte check against the author's block is the case replay, not these tests.
"""
import io
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine"))

import ose.commands  # noqa: E402,F401
from ose import missing as M  # noqa: E402
from ose.dataset import Dataset, Variable  # noqa: E402
from ose.errors import Unsupported  # noqa: E402
from ose.interp import Interp  # noqa: E402


def flt(name, values, fmt="%9.0g"):
    data = [M.SYSMISS if v is None else v for v in values]
    return Variable(name, "float", np.array(data, dtype=np.float64), fmt)


def txt(name, values, fmt="%9s"):
    width = max([len(v) for v in values] + [1])
    return Variable(name, f"str{width}", np.array(values, dtype=object), fmt)


def session(variables, linesize=80):
    out = io.StringIO()
    it = Interp(out=out)
    it.set_width(int(linesize) - 1)  # linesize N prints at width N-1 (the legacy unit)
    it.ds = Dataset(variables)
    return it, out


def listing(variables, command="list", linesize=80):
    it, out = session(variables, linesize)
    it.exec_line(command)
    return out.getvalue().split("\n")


BASIC = [
    txt("grp", ["a", "bb", "ccc", "dd", "e", "ff", "g"]),
    flt("x", [1, None, -3, 40, 5, 6, 7]),
    flt("y", [1.5, 2.25, -.5, 10, 0, 7.125, 3]),
]


def test_basic_layout_exact():
    lines = listing(BASIC)
    assert lines[0] == ""
    assert lines[1] == "     +" + "-" * 18 + "+"
    assert lines[2] == "     | grp    x       y |"
    assert lines[3] == "     |" + "-" * 18 + "|"
    assert lines[4] == "  1. |   a    1     1.5 |"
    assert lines[5] == "  2. |  bb    .    2.25 |"
    assert lines[6] == "  3. | ccc   -3     -.5 |"
    assert lines[7] == "  4. |  dd   40      10 |"
    assert lines[8] == "  5. |   e    5       0 |"
    assert lines[9] == "     |" + "-" * 18 + "|"
    assert lines[10] == "  6. |  ff    6   7.125 |"
    assert lines[11] == "  7. |   g    7       3 |"
    assert lines[12] == "     +" + "-" * 18 + "+"
    assert lines[13:] == [""]


def test_a_name_wider_than_its_cells_sets_the_width_and_is_right_aligned_like_them():
    lines = listing([txt("label", ["u", "v"]), flt("count", [7, 12])])
    assert lines[2] == "     | label   count |"
    assert lines[4] == "  1. |     u       7 |"
    assert lines[5] == "  2. |     v      12 |"


def test_a_varlist_picks_and_orders_the_columns():
    lines = listing(BASIC, "list y grp in 1/3")
    assert lines[2] == "     |    y   grp |"
    assert lines[4] == "  1. |  1.5     a |"
    assert lines[6] == "  3. |  -.5   ccc |"
    assert lines[7] == "     +" + "-" * 12 + "+"
    assert listing(BASIC, "list x in f/l")[4] == "  1. |  1 |"
    assert len(listing(BASIC, "list x in 1/2")) == 8


def test_a_range_from_two_past_a_fifth_row_refuses():
    # counted from the first listed row the rule falls after 6, counted by number after 5: no open block decides
    assert "not witnessed" in refused(BASIC, command="list x in 2/7")


def test_three_digit_observation_numbers_keep_the_column_and_the_rule_stays_every_fifth_row():
    lines = listing([flt("n", list(range(1, 121)))])

    def at(obs):                    # header takes lines 0-3; one rule line precedes every row after a multiple of 5
        return lines[3 + obs + (obs - 1) // 5]

    assert at(1) == "  1. |   1 |"
    assert at(99) == " 99. |  99 |"
    assert at(100) == "100. | 100 |"
    assert at(120) == "120. | 120 |"
    rule = "     |" + "-" * 5 + "|"
    assert lines[3 + 5 + 1] == rule and lines[3 + 100 + 19 + 1] == rule
    assert sum(1 for ln in lines if ln == rule) == 1 + 23     # under the header, then after rows 5, 10, ... 115


def test_quiet_list_still_prints_nothing():
    it, out = session(BASIC)
    it.exec_line("quietly list")
    assert out.getvalue() == ""


@pytest.mark.parametrize("command, shape", [
    ("list, clean", "list option clean with output shown"),
    ("list, noobs", "list option noobs with output shown"),
    ("list x, separator(0)", "list option separator with output shown"),
    ("list x, nolabel", "list option nolabel with output shown"),
    ("list x, abbreviate(5)", "list option abbreviate with output shown"),
    ("list x if x > 4 in 1/7", "list with both if and in"),
    ("list x x", "list naming a variable twice"),
])
def test_refused_shapes_name_the_shape(command, shape):
    it, out = session(BASIC)
    with pytest.raises(Unsupported) as error:
        it.exec_line(command)
    assert shape in str(error.value)
    assert out.getvalue() == ""


def refused(variables, command="list", linesize=80):
    it, out = session(variables, linesize)
    with pytest.raises(Unsupported) as error:
        it.exec_line(command)
    assert out.getvalue() == ""
    return str(error.value)


def test_value_label_display_format_and_wide_name_refuse():
    labelled = flt("grade", [1, 2])
    labelled.vlabel = "gradelab"
    assert "value label" in refused([labelled])
    assert "%-9s" in refused([txt("w", ["a"], "%-9s")])
    assert "%8.2f" in refused([flt("w", [1], "%8.2f")])
    assert "longer than 9" in refused([flt("tenletters", [1])])


def test_values_the_layout_does_not_cover_refuse():
    assert "exponent" in refused([flt("big", [1e12])])
    assert "whole digits" in refused([flt("v", [1.5], "%8.0g")])
    assert "non-ASCII" in refused([txt("s", ["café"])])
    assert "leading or trailing" in refused([txt("s", [" a"])])
    assert "no observations" in refused([flt("v", [])])
    assert "four-digit observation numbers" in refused([flt("n", list(range(1000)))])


def test_whole_numbers_print_in_any_automatic_width_and_9_shows_fractions():
    assert listing([flt("k", [12, -4], "%8.0g")])[4] == "  1. | 12 |"
    assert listing([flt("k", [0.25], "%9.0g")])[4] == "  1. | .25 |"


def test_a_table_within_five_columns_of_the_line_refuses():
    names = [f"v{i}" for i in range(10)]
    wide = [flt(n, [1]) for n in names]                   # 5 + 1 + (2 + 10*2 + 27) + 1 = 56
    assert refused(wide, linesize=60)
    assert listing(wide, linesize=62)[2].startswith("     | v0")
    assert "display mode" in refused(wide, linesize=40)


def test_bare_list_refuses_while_a_variable_is_not_built():
    it, out = session([flt("aa", [1, 2])])
    it.ds.unbuilt["zz"] = "a command"
    with pytest.raises(Unsupported, match="reads the variable list"):
        it.exec_line("list")
    it.exec_line("list aa")
    assert "  1. |  1 |" in out.getvalue()


def test_a_range_starting_off_a_multiple_of_five_refuses_only_where_the_rules_differ():
    values = [flt("aa", list(range(1, 21)))]
    assert "not witnessed" in refused(values, command="list aa in 3/12")
    assert len(listing(values, command="list aa in 2/5")) == 10                 # no rule inside: both agree
    rows = listing(values, command="list aa in 6/12")                         # both put a rule after 10
    assert [line for line in rows if line.startswith("     |-")] == ["     |----|"] * 2


def test_if_lists_the_selected_rows_under_their_own_observation_numbers():
    lines = listing(BASIC, "list grp y if x > 4 & x < 10")
    assert lines[1] == "     +" + "-" * 13 + "+"
    assert lines[2] == "     | grp       y |"
    assert lines[4] == "  5. |   e       0 |"
    assert lines[5] == "  6. |  ff   7.125 |"
    assert lines[6] == "  7. |   g       3 |"
    assert lines[7] == "     +" + "-" * 13 + "+"
    assert lines[8:] == [""]


def test_if_selecting_nothing_or_reaching_a_five_digit_number_refuses():
    assert "no observations" in refused(BASIC, "list x if x == 99")
    many = [flt("n", list(range(1, 10001)))]
    assert "five-digit observation numbers" in refused(many, "list n if n > 9998")
    assert listing(many, "list n if n == 9999")[4] == "9999. | 9999 |"


def tagged(n, picks, labels):
    """n observations; `tag` is 1 at the 1-based observation numbers in picks, whose `place` is labels[k]."""
    place = ["x"] * n
    for obs, label in zip(picks, labels):
        place[obs - 1] = label
    return [txt("place", place, "%16s"), flt("code", [i * 3 for i in range(1, n + 1)]),
            flt("tag", [1 if i + 1 in picks else 0 for i in range(n)])]


def test_if_two_rows_under_100_keep_their_numbers_in_the_usual_four_wide_field():
    # the shape of 93GQFW 10192551.log l.750: two selected rows, numbered under 100, out of a few hundred
    lines = listing(tagged(170, [21, 64], ["Kalvaria", "Ostrelund"]), "list place if tag==1")
    assert lines == [
        "",
        "     +-----------+",
        "     |     place |",
        "     |-----------|",
        " 21. |  Kalvaria |",
        " 64. | Ostrelund |",
        "     +-----------+",
        "",
    ]


def test_if_eleven_rows_over_four_digit_numbers_widen_the_field_and_rule_every_fifth_listed_row():
    # the shape of 93GQFW 10192559.log l.1673: 2-, 3- and 4-digit numbers; the field is 5 wide, the box starts
    # after 6 blanks, and the rules follow the 5th and 10th listed rows (1003., 2007.), not the multiples of 5
    # (a by-number rule would fall before 731., 1206. and 2011.)
    picks = [48, 731, 744, 1002, 1003, 1018, 1206, 1240, 1999, 2007, 2011]
    labels = ["Abo", "Brenmark", "Brenmark", "Cassel", "Cassel", "Cassel", "Dunholt", "Ervo", "Faro Islands",
              "Faro Islands", "Gant"]
    lines = listing(tagged(2400, picks, labels), "list place code if tag==1")
    rule = "      |" + "-" * 21 + "|"
    assert lines == [
        "",
        "      +" + "-" * 21 + "+",
        "      |        place   code |",
        rule,
        "  48. |          Abo    144 |",
        " 731. |     Brenmark   2193 |",
        " 744. |     Brenmark   2232 |",
        "1002. |       Cassel   3006 |",
        "1003. |       Cassel   3009 |",
        rule,
        "1018. |       Cassel   3054 |",
        "1206. |      Dunholt   3618 |",
        "1240. |         Ervo   3720 |",
        "1999. | Faro Islands   5997 |",
        "2007. | Faro Islands   6021 |",
        rule,
        "2011. |         Gant   6033 |",
        "      +" + "-" * 21 + "+",
        "",
    ]


def test_if_with_a_missing_value_compares_it_as_larger_than_any_number_and_lists_the_row():
    # as in the `if` row-selection rules: `.` > 3 is true, so observations 2 and 5 are listed with 3
    lines = listing([flt("x", [1, None, 5, 2, None]), flt("k", [10, 20, 30, 40, 50])], "list x k if x > 3")
    assert lines[2:] == ["     | x    k |", "     |--------|",
                         "  2. | .   20 |", "  3. | 5   30 |", "  5. | .   50 |", "     +--------+", ""]


def test_four_digit_numbers_without_if_still_refuse():
    many = [flt("n", list(range(1, 1201)))]
    assert "four-digit observation numbers are not witnessed without if" in refused(many, "list n in 996/1000")
    assert "four-digit" in refused(many)


def test_the_number_field_follows_the_listed_numbers_not_the_dataset_size():
    # 9SGB7P 7066380.log l.191: `in 1/10` of a dataset with four-digit observation counts keeps the 4-wide field
    many = [flt("n", list(range(1, 1201)))]
    lines = listing(many, "list n in 1/3")
    assert lines[1].startswith("     +") and lines[4].startswith("  1. | ") and lines[6].startswith("  3. | ")
    lines = listing(many, "list n if n == 7 | n == 1100")
    assert lines[1].startswith("      +") and lines[4:6] == ["   7. |    7 |", "1100. | 1100 |"]


LONG = [flt("abcdefghijklmn", [1.25, 2]), flt("abcdefghijklmn_extra", [.5, .75]), flt("abcdefzzzzzzn", [1, 2])]


def test_a_long_name_over_narrow_automatic_cells_abbreviates_in_8_by_the_summarize_rule():
    lines = listing(LONG, "list abcdefghijklmn abcdefghijklmn_extra")
    assert lines[2] == "     | abcde~mn   abcdef~a |"      # abcdef~n would also fit abcdefzzzzzzn
    assert lines[4] == "  1. |     1.25         .5 |"


def test_long_names_outside_the_witnessed_shape_refuse():
    assert "13+ characters" in refused([flt("elevenchars", [1])])
    assert "13+ characters" in refused([flt("abcdefghijklmn", [-.1234567])])
    assert "13+ characters" in refused([flt("abcdefghijklmn", [1], "%10.0g")])
    assert "13+ characters" in refused([txt("abcdefghijklmn", ["a"])])


def test_a_unique_numeric_tail_stays_whole_in_8():
    names = [flt("abcdefghi1990", [1.5, 2]), flt("abcdefghi1990_extra", [1, 2]), flt("abcdefghij005e", [3, 4])]
    lines = listing(names, "list abcdefghi1990 abcdefghij005e")
    assert lines[2] == "     | abc~1990   abc~005e |"   # the summarize rule alone gives abcdef~0 and abcdef~e
    assert lines[4] == "  1. |      1.5          3 |"


def test_a_numeric_tail_shared_by_another_column_refuses():
    # the summarize rule would print abcdef~0 for the first; the logs' shorter-suffix fallback is not a list witness
    pair = [flt("abcdefgh_x1990", [1]), flt("abcxxxxxx_1990", [2])]
    assert "not unique" in refused(pair)
    assert "not unique" in refused(pair + [flt("y", [3])], "list abcdefgh_x1990 y")
    # a short column colliding at a shorter suffix stops the search, as in the summarize rule
    assert "not unique" in refused([flt("abcdefghi1990", [1]), flt("abcdefx0", [2])], "list abcdefghi1990")


def test_digit_endings_outside_the_numeric_tail_refuse():
    assert "lone digit" in refused([flt("abcdefghijk_1", [1])])
    assert "lone digit" in refused([flt("abcdefgh12345", [1])])   # not abc~2345: the run is five digits


def test_if_rules_follow_the_listed_rows_not_the_observation_numbers():
    values = [flt("aa", list(range(1, 21)))]
    lines = listing(values, "list aa if aa >= 10 & aa <= 12")     # observation 10 is a multiple of 5
    assert [line for line in lines if line.startswith("     |-")] == ["     |----|"]   # the header rule only
    assert lines[4:7] == [f"{n:>3}. | {n:>2} |" for n in range(10, 13)]


def test_if_with_in_refuses():
    assert "both if and in" in refused(BASIC, "list x if x > 4 in 1/7")
