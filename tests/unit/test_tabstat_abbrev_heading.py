"""Headings of a grouped tabstat in a width-8 column, and the table split into two panels."""
from io import StringIO
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine"))

from ose import commands  # noqa: E402,F401
from ose.dataset import Dataset, Variable  # noqa: E402
from ose.errors import Unsupported  # noqa: E402
from ose.headings import abbrev_heading  # noqa: E402
from ose.interp import Interp  # noqa: E402

MEMORY = ["wage_sct91", "pay_soy_p50", "pay_soy_y2010", "pay_mze_y2010", "GDPgrowth1989"]


@pytest.mark.parametrize(("name", "heading"), [
    ("wage_sct91", "wage_~91"),
    ("pay_soy_p50", "pay_s~50"),
    ("pay_soy_y2010", "pay_s~10"),
    ("pay_mze_y2010", "pay_mz~0"),
])
def test_heading_in_the_five_name_memory(name, heading):
    assert abbrev_heading(name, MEMORY, 8) == heading


def test_a_tail_of_three_or_four_that_nothing_matches_has_no_witnessed_form():
    with pytest.raises(Unsupported, match="no witnessed form"):
        abbrev_heading("GDPgrowth1989", MEMORY, 8)


def test_a_name_that_fits_prints_whole():
    assert abbrev_heading("gdp1989", MEMORY, 8) == "gdp1989"
    assert abbrev_heading("gdpgrow1", MEMORY, 8) == "gdpgrow1"


def test_one_trailing_character_when_only_that_name_ends_in_it():
    assert abbrev_heading("wage_sct1", ["wage_sct1"], 8) == "wage_s~1"


def test_a_colliding_two_digit_tail_falls_to_one_trailing_character():
    assert abbrev_heading("wage_sct91", ["wage_sct91", "wage_cct91"], 8) == "wage_s~1"


def test_a_colliding_four_digit_tail_does_not_take_the_next_longer_suffix():
    # pay_soy_y2010 / pay_mze_y2010 share the whole tail; the first needs two characters only because
    # pay_soy_p50 also ends in 0.
    assert abbrev_heading("pay_mze_y2010", MEMORY, 8) == "pay_mz~0"
    assert abbrev_heading("pay_mze_y2010", ["pay_mze_y2010", "pay_soy_y2010"], 8) == "pay_mz~0"


@pytest.mark.parametrize("name", ["gdp_growth_19891", "gdp_growth_198912", "gdp_growth_1989a"])
def test_a_tail_of_five_characters_is_refused_even_when_it_collides(name):
    other = name[:-2] + "00"
    with pytest.raises(Unsupported, match="no witnessed form"):
        abbrev_heading(name, [name, other], 8)


def test_a_three_digit_tail_that_collides_is_not_refused():
    names = ["rate_zone_750", "rate_area_750"]
    assert abbrev_heading(names[0], names, 8) == "rate_z~0"


def test_a_name_without_a_digit_tail_keeps_one_character_when_that_names_one_variable():
    assert abbrev_heading("harvest_total", ["harvest_total"], 8) == "harves~l"
    assert abbrev_heading("harvest_total", ["harvest_total", "harvest_rate"], 8) == "harves~l"


@pytest.mark.parametrize("memory", [["harvest_total", "harvest_level"],
                                    ["harvest_total", "harvest_level", "harvest_oval"],
                                    ["crop_yield_x1", "crop_yield_y1"]])
def test_two_or_more_kept_characters_that_are_not_all_digits_are_refused(memory):
    # The open log keeps two characters only inside a numeric tail; `harve~al` or `crop_~x1` has no witness.
    with pytest.raises(Unsupported, match="not all digits"):
        abbrev_heading(memory[0], memory, 8)


def test_a_pattern_matched_only_by_the_name_with_nothing_between_is_refused():
    # `harves~l` names `harvesl` only if `~` may stand for no characters; no open log settles that.
    with pytest.raises(Unsupported, match="no witness shows"):
        abbrev_heading("harvest_total", ["harvest_total", "harvesl"], 8)
    with pytest.raises(Unsupported, match="no witness shows"):
        abbrev_heading("wage_sct91", ["wage_sct91", "wage_91"], 8)


def test_the_headings_of_renamed_variables_have_the_same_shapes():
    # Every letter replaced by another one (a bijection): same collisions, so the same shape of heading.
    cipher = str.maketrans("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ",
                           "qwertyuiopasdfghjklzxcvbnmQWERTYUIOPASDFGHJKLZXCVBNM")
    renamed = [name.translate(cipher) for name in MEMORY]
    for original, name in zip(MEMORY[:4], renamed):
        assert abbrev_heading(name, renamed, 8) == abbrev_heading(original, MEMORY, 8).translate(cipher)
    with pytest.raises(Unsupported, match="no witnessed form"):
        abbrev_heading(renamed[4], renamed, 8)


def _table(names, group_values=(1., 2., 1.), width=None, extra=()):
    output = StringIO()
    interpreter = Interp(out=output)
    if width is not None:
        interpreter.set_width(width)
    interpreter.ds = Dataset([
        *[Variable(name, "double", np.array([1.5, 2.5, 4.0])) for name in (*names, *extra)],
        Variable("period", "int", np.array(group_values)),
    ])
    return interpreter, output


def test_tabstat_prints_the_headings_of_the_function():
    interpreter, output = _table(MEMORY[:4], extra=MEMORY[4:])
    interpreter.dispatch("tabstat " + " ".join(MEMORY[:4]) + ", by(period)")
    header = output.getvalue().splitlines()[4]
    assert header.split("|")[1].split() == ["wage_~91", "pay_s~50", "pay_s~10", "pay_mz~0"]


def test_tabstat_prints_a_collision_when_both_counts_agree():
    interpreter, output = _table(["wage_sct91", "wage_cct91"])
    interpreter.dispatch("tabstat wage_sct91 wage_cct91, by(period)")
    assert output.getvalue().splitlines()[4].split("|")[1].split() == ["wage_s~1", "wage_c~1"]


def test_tabstat_refuses_two_long_names_whose_headings_need_letters_beyond_the_last():
    interpreter, output = _table(["growth_rate_a", "growth_ratio_a"])
    with pytest.raises(Unsupported, match="not all digits"):
        interpreter.dispatch("tabstat growth_rate_a growth_ratio_a, by(period)")
    assert output.getvalue() == ""


def test_tabstat_refuses_a_table_where_the_two_counts_give_different_headings():
    # In the table alone wage_sct91 keeps its whole tail; with wage_cct91 in memory it would not.
    interpreter, output = _table(["wage_sct91", "other_value"], extra=["wage_cct91"])
    with pytest.raises(Unsupported, match="heading depends on whether other variables in memory"):
        interpreter.dispatch("tabstat wage_sct91 other_value, by(period)")
    assert output.getvalue() == ""


def test_tabstat_refuses_a_tail_without_a_witnessed_form_before_printing():
    interpreter, output = _table(MEMORY[4:] + ["short_a"])
    with pytest.raises(Unsupported, match="no witnessed form"):
        interpreter.dispatch("tabstat GDPgrowth1989 short_a, by(period)")
    assert output.getvalue() == ""


def _panels(count, width):
    names = [f"v{index:02d}" for index in range(count)]
    interpreter, output = _table(names, width=width)
    interpreter.dispatch("tabstat " + " ".join(names) + ", by(period)")
    return output.getvalue().splitlines()


def test_a_table_that_overflows_the_line_splits_into_two_panels():
    lines = _panels(19, 169)
    heads = [index for index, line in enumerate(lines) if line.startswith("  period |")]
    assert len(heads) == 2
    first, second = (lines[index].split("|")[1].split() for index in heads)
    assert first + second == [f"v{index:02d}" for index in range(19)]
    # Each panel is a whole table: header, rule, 2 group rows, rule, total, closing rule.
    for head, count in zip(heads, (len(first), len(second))):
        width = 10 + 10 * count
        assert [len(lines[head + offset]) for offset in (0, 1, 2, 3, 4, 5, 6)] == [width] * 7
        assert lines[head + 1].startswith("---------+") and lines[head + 4].startswith("---------+")
    assert lines[heads[1] - 1] == ""
    assert max(len(line) for line in lines) <= 169


def test_the_panel_size_follows_the_line_width_not_the_count():
    lines = _panels(30, 169)
    heads = [line for line in lines if line.startswith("  period |")]
    assert [len(line.split("|")[1].split()) for line in heads] == [15, 15]
    lines = _panels(16, 169)
    heads = [line for line in lines if line.startswith("  period |")]
    assert [len(line.split("|")[1].split()) for line in heads] == [15, 1]


def test_a_third_panel_is_refused_before_printing():
    interpreter, output = _table([f"v{index:02d}" for index in range(31)], width=169)
    with pytest.raises(Unsupported, match="panel break"):
        interpreter.dispatch("tabstat " + " ".join(f"v{index:02d}" for index in range(31)) + ", by(period)")
    assert output.getvalue() == ""


def test_a_break_at_another_line_width_is_refused():
    interpreter, output = _table([f"v{index:02d}" for index in range(19)], width=120)
    with pytest.raises(Unsupported, match="panel break"):
        interpreter.dispatch("tabstat " + " ".join(f"v{index:02d}" for index in range(19)) + ", by(period)")
    assert output.getvalue() == ""
