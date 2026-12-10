"""Long names in the coefficient table's name column (ose.table.coef_abbrev), on invented names.

The rule and its witnesses are in docs/estimators/regress.md, "Long names in the name column"; the open-list replays
are in tests/unit/logderived/test_coef_abbrev_logs.py.
"""
import io
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "engine"))

from ose import commands  # noqa: E402,F401
from ose.errors import Unsupported  # noqa: E402
from ose.interp import Interp  # noqa: E402
from ose.table import abbrev, coef_abbrev  # noqa: E402


@pytest.mark.parametrize("name,others,shown", [
    # nothing else matches the last character: last character, as before
    ("outcomevariable", ["outcomevar", "y"], "outcomevar~e"),
    ("wave3indicators9", ["wave3indicators8"], "wave3indic~9"),
    # numeric tails of 2 and 4 digits are kept whole
    ("harvestsample2006", [], "harvest~2006"),
    ("district_share_08", ["district_share_07"], "district_~08"),
    # ... and so are 3 digits, and digits closed by a letter up to four characters (logderived/test_coef_tails_logs.py)
    ("harvestsample206", [], "harvests~206"),
    ("harvestsample06b", [], "harvests~06b"),
    # ... and a longer suffix is tried when another variable matches the whole tail
    ("cropyieldarea2006", ["cropyieldtotal2006"], "cropyi~a2006"),
    # fewest trailing characters naming one variable: 6 here, letters and underscores included
    ("turnoverrate_A_base", ["turnoverrate_B_base"], "turno~A_base"),
    # the last digit is shared, so letters then a digit are kept
    ("indexpanel_2_q1", ["indexpanel_2_1"], "indexpane~q1"),
    # a variable that prints whole (12 characters) still counts
    ("netgainrxmaxmin", ["netgainrxmin", "netgainrxmax"], "netgai~axmin"),
    # a name that only starts like this one does not count
    ("salesgrowthrate", ["salesgrowthratx"], "salesgrowt~e"),
    # one character between prefix and suffix is a match (NNRVNC's collider has one)
    ("regionincomeq", ["regioninco_q"], "regioninc~eq"),
])
def test_fewest_trailing_characters_that_name_one_variable(name, others, shown):
    assert coef_abbrev(name, [name, *others]) == shown
    assert abbrev(name, 12, names=[name, *others]) == shown


def test_the_old_rule_where_nothing_collides():
    """Property: with no other variable matching `first10~last`, the rule is the one-character rule."""
    rng = np.random.default_rng(30177)
    letters = list("abcdefghijklmnopqrstuvwxyz_")
    for _ in range(500):
        name = "".join(rng.choice(letters, int(rng.integers(13, 33))))
        others = ["".join(rng.choice(letters, int(rng.integers(1, 33)))) for _ in range(20)]
        others = [o for o in others if not (o.startswith(name[:10]) and o.endswith(name[-1]))]
        assert coef_abbrev(name, [name, *others]) == abbrev(name, 12)


def test_the_label_names_one_variable():
    """Property: the printed `prefix~suffix` matches the name and no other variable in memory."""
    rng = np.random.default_rng(1)
    for _ in range(300):
        stem = "".join(rng.choice(list("abcdefgh"), 6))
        pool = [stem + "".join(rng.choice(list("xyz_"), int(rng.integers(7, 12)))) for _ in range(8)]
        pool = sorted(set(pool))
        for name in pool:
            try:
                label = coef_abbrev(name, pool)
            except Unsupported:
                continue
            prefix, suffix = label.split("~")
            assert len(label) == 12 and name.startswith(prefix) and name.endswith(suffix)
            assert [n for n in pool if n.startswith(prefix) and n.endswith(suffix)] == [name]


@pytest.mark.parametrize("name,others,match", [
    ("harvestsample20060", [], "numeric tail"),          # 5 digits
    ("harvestsamp200601", [], "numeric tail"),           # 6 digits
    ("harvestsamp2006b", [], "numeric tail"),            # 4 digits and a letter: five characters
    ("regionincomeq", ["regioninco"], None),             # too short to match: not a collider
    ("régionincomes", [], "non-ASCII"),
])
def test_unwitnessed_shapes_refuse(name, others, match):
    if match is None:
        assert coef_abbrev(name, [name, *others]) == "regioninco~q"
        return
    with pytest.raises(Unsupported, match=match):
        coef_abbrev(name, [name, *others])


def test_zero_gap_collider_refuses():
    """`regioninco` + `q` with nothing between is itself a variable of 11 characters: whether `~` stands for no
    characters is not in any log."""
    with pytest.raises(Unsupported, match="nothing between"):
        coef_abbrev("regionincomeq", ["regionincomeq", "regionincoq"])


def test_other_widths_keep_one_character_only():
    assert coef_abbrev("respondents_trust_council", ["respondents_trust_council"], 20) == "respondents_trust_~l"
    with pytest.raises(Unsupported, match="20-wide"):
        coef_abbrev("respondents_trust_council", ["respondents_trust_council", "respondents_trust_counsel"], 20)
    with pytest.raises(Unsupported, match="16-wide"):
        coef_abbrev("wave_participation_08", ["wave_participation_08"], 16)


def test_callers_outside_coefficient_tables_keep_the_last_character():
    assert abbrev("harvestsample2006", 12) == "harvestsam~6"


def test_regress_table_counts_variables_outside_the_regression(tmp_path):
    """End to end: `netgainrxmin` is in memory but not in the regression, and it decides the label."""
    out = io.StringIO()
    it = Interp(cwd=str(tmp_path), out=out)
    it.run_file(_script(tmp_path, ["set obs 43", "gen y = mod(_n, 7) + _n / 3", "gen netgainrxmaxmin = mod(_n, 5)",
                                   "gen netgainrxmin = mod(_n, 3)", "gen harvestsample2006 = mod(_n * 7, 11)",
                                   "regress y netgainrxmaxmin harvestsample2006"]))
    rows = [line.split("|")[0] for line in out.getvalue().splitlines() if "|" in line]
    assert "netgai~axmin " in rows and "harvest~2006 " in rows
    out.truncate(0)
    out.seek(0)
    it.exec_line("drop netgainrxmin")
    it.exec_line("regress y netgainrxmaxmin harvestsample2006")
    rows = [line.split("|")[0] for line in out.getvalue().splitlines() if "|" in line]
    assert "netgainrxm~n " in rows


def _script(tmp_path, lines):
    path = tmp_path / "t.do"
    path.write_text("\n".join(lines) + "\n")
    return str(path)


def test_lincom_header_counts_variables_in_memory(tmp_path):
    out = io.StringIO()
    it = Interp(cwd=str(tmp_path), out=out)
    it.run_file(_script(tmp_path, ["set obs 43", "gen netgainrxmaxmin = mod(_n, 7) + _n / 3", "gen x = mod(_n, 5)",
                                   "gen netgainrxmin = mod(_n, 3)", "quietly regress netgainrxmaxmin x"]))
    out.truncate(0)
    out.seek(0)
    it.exec_line("lincom x")
    assert any(line.startswith("netgai~axmin | Coefficient") for line in out.getvalue().splitlines())


def test_table_after_a_command_that_leaves_unbuilt_variables(tmp_path):
    """psmatch2 leaves variables we do not build (`_id`, `_n1`, `_nn`, `_pdif`). Their names are known, so a later
    coefficient table counts them instead of refusing; with short names in the table nothing changes."""
    out = io.StringIO()
    it = Interp(cwd=str(tmp_path), out=out)
    it.run_file(_script(tmp_path, ["set obs 40", "gen treatgroup = mod(_n, 2)", "gen x = mod(_n * 7, 11) / 10",
                                   "gen netgainrxmaxmin = x + mod(_n, 3)",
                                   "quietly psmatch2 treatgroup x, common ties logit caliper(0.5)"]))
    assert it.ds.unbuilt
    out.truncate(0)
    out.seek(0)
    it.exec_line("regress netgainrxmaxmin x treatgroup")
    assert any(line.startswith("netgainrxm~n | Coefficient") for line in out.getvalue().splitlines())


def test_mlogit_panel_header_counts_variables_in_memory(tmp_path):
    out = io.StringIO()
    it = Interp(cwd=str(tmp_path), out=out)
    it.run_file(_script(tmp_path, ["set obs 300", "gen spend = mod(_n * 37, 101) / 10",
                                   "gen choiceoutcomes = 1 + mod(_n * 7, 3)", "gen choiceoutc_s = 1"]))
    out.truncate(0)
    out.seek(0)
    it.exec_line("mlogit choiceoutcomes spend, base(1)")
    heads = [line for line in out.getvalue().splitlines() if "| Coefficient" in line]
    assert heads and heads[0].startswith("choiceout~es |")
