"""Exponent form of the automatic %w.0g text keeps the mantissa digits the width budget gives.

The rule (engine/ose/fmt.py): the number's text may use w-1 characters (the last one is the sign column).
'e-18' costs four, the mantissa takes the rest as 'd.dd...': %9.0g gives two decimals, %8.0g one, %7.0g none,
%10.0g three, %11.0g four. A trailing zero is a digit like any other. Fixed-point text still drops its
trailing zeros. Values here are invented; each expectation is written from the rule above.
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "engine"))

from ose.fmt import fmt_num, gnum  # noqa: E402

# (width, value, expected): the same value 1.3e-18 at every served width, trailing zero kept where room allows
BUDGET = [
    (7, 1.3e-18, "1e-18"),
    (8, 1.3e-18, "1.3e-18"),
    (9, 1.3e-18, "1.30e-18"),
    (10, 1.3e-18, "1.300e-18"),
    (11, 1.3e-18, "1.3000e-18"),
]


@pytest.mark.parametrize("w, x, want", BUDGET)
def test_trailing_zero_of_the_mantissa_is_kept_to_the_budget(w, x, want):
    assert gnum(x, w) == want
    assert len(want) == (w - 1 if w >= 8 else w - 2), "the text uses the whole budget (w=7 has one spare character)"


def test_width_nine_matches_the_default():
    assert gnum(2.5e-17) == gnum(2.5e-17, 9) == "2.50e-17"


@pytest.mark.parametrize("w, x, want", [
    (9, 6.4e-34, "6.40e-34"),
    (9, -6.4e-34, "-6.40e-34"),
    (9, 1.0e-05, "1.00e-05"),
    (9, 1.234e+20, "1.23e+20"),
    (9, 1.5e+20, "1.50e+20"),
    (8, 1.5e+20, "1.5e+20"),
    (9, 9.996e-17, "1.00e-16"),      # the carry moves the exponent; the mantissa keeps its digits
    (9, 4.44e-16, "4.44e-16"),
    (9, 1e-100, "1.0e-100"),         # three exponent digits cost one decimal at this width
    (9, 1.34e-100, "1.3e-100"),
    (9, -1.34e-100, "-1.3e-100"),
    (8, 1.34e-100, "1e-100"),
    (9, 9.96e-155, "1.0e-154"),     # rounds up into the next exponent; five tail characters, one decimal
])
def test_cases_next_to_the_rule(w, x, want):
    assert gnum(x, w) == want


@pytest.mark.parametrize("w", [7, 8, 9, 10, 11])
def test_text_never_longer_than_the_budget_across_the_exponent_range(w):
    for e in list(range(-300, -4)) + list(range(10, 300)):
        for lead in (1.0, 1.3, 2.5, 9.5, 9.996, 7.77):
            for sign in (1, -1):
                text = gnum(sign * lead * 10.0 ** e, w)
                body = text.lstrip("-")
                assert len(body) <= max(w - 1, 5), (w, text)
                assert "e" in body


def test_fixed_point_text_still_drops_trailing_zeros():
    assert gnum(0.5, 9) == ".5"
    assert gnum(2.5, 9) == "2.5"
    assert gnum(0.0125, 9) == ".0125"
    assert gnum(1234.5, 9) == "1234.5"
    assert gnum(100, 9) == "100"


def test_fixed_point_boundary_is_unchanged():
    # below 1e-4 the engine switches to exponent form; 1e-4 itself stays fixed-point
    assert gnum(1e-4, 9) == ".0001"
    assert gnum(9.5e-5, 9) == "9.50e-05"


@pytest.mark.parametrize("fmt, x, want", [
    ("%9.0g", 1.3e-18, " 1.30e-18"),
    ("%8.0g", 1.3e-18, " 1.3e-18"),
    ("%7.0g", 1.3e-18, "  1e-18"),
    ("%10.0g", 1.3e-18, " 1.300e-18"),
    ("%-9.0g", 1.3e-18, "1.30e-18 "),
])
def test_display_format_pads_the_longer_text(fmt, x, want):
    assert fmt_num(x, fmt) == want


@pytest.mark.parametrize("fmt, x, want", [
    ("%9.3g", 1.3e-18, "1.3e-18"),     # an explicit digit count is the format's own rule, untouched
    ("%9.2e", 1.3e-18, "1.30e-18"),
])
def test_other_format_kinds_are_untouched(fmt, x, want):
    assert fmt_num(x, fmt).strip() == want
