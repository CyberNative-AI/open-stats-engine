"""Root MSE display in the regress header (invented values only)."""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "engine"))

from ose.commands.regress import rmse_text  # noqa: E402
from ose.errors import Unsupported  # noqa: E402


@pytest.mark.parametrize("x", [0.0123456789, 0.0456789123, 0.0987654321])
def test_below_point_one_prints_five_decimals_without_leading_zero(x):
    # Witnessed: unweighted open Root MSE values in [.01, .1) print six characters
    # (none of 63 has seven), so five significant digits would be wrong here.
    text = rmse_text(x)
    assert text.startswith(".0") and len(text) <= 6
    assert float(text) == round(x, 5)


@pytest.mark.parametrize("x", [0.123456789, 1.23456789, 12.3456789, 1234.56789, 12345.6789])
def test_from_point_one_up_prints_five_significant_digits(x):
    text = rmse_text(x)
    assert float(text) == float(f"{x:.5g}")
    assert not text.startswith("0")


def test_trailing_zeros_are_dropped():
    assert rmse_text(0.5) == ".5"
    assert rmse_text(12.5) == "12.5"
    assert rmse_text(0.0125) == ".0125"


@pytest.mark.parametrize("x", [0.00987654321, 0.000123, 100000.0])
def test_unwitnessed_range_refuses(x):
    # Below .01 the five-decimal and four-significant-digit readings disagree.
    with pytest.raises(Unsupported):
        rmse_text(x)
