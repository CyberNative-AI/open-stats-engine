"""Shared Newton step and stopping rule (engine/ose/ml.py) on invented one-dimensional log likelihoods."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "engine"))
from ose import ml as ML  # noqa: E402


def line(peak, curve=1.0):
    """A concave log likelihood along the direction with its maximum at step length `peak`; f(s) -> (value, s)."""
    return lambda s: (-curve * (s - peak) ** 2, s)


def test_full_step_kept_when_the_next_eighth_does_not_help():
    s, (v, payload) = ML.step(line(1.0), -1.0)
    assert s == 1.0 and payload == 1.0 and v == 0.0


def test_increments_double_and_skip_a_higher_eighth():
    # peak 1.2: f(1.25) > f(1.125) > f(1), but the next tried length after 1.125 is 1.375 (lower), so 1.125 stays.
    # A 1/8-at-a-time search would take 1.25; the 51WMNS traces take 1.125.
    f = line(1.2)
    assert f(1.25)[0] > f(1.125)[0]
    assert ML.step(f, -1.0)[0] == 1.125


def test_reachable_lengths_are_one_plus_sums_of_doubling_eighths():
    assert ML.step(line(1.4), -5.0)[0] == 1.375
    assert ML.step(line(1.7), -5.0)[0] == 1.875
    assert ML.step(line(2.9), -50.0)[0] == 2.875


def test_halves_on_a_fall_and_never_expands_after_halving():
    f = line(0.45, curve=10.0)          # f(1) = -3.025 is below the current value -2.0
    assert ML.step(f, -2.0)[0] == 0.5   # f(0.5) = -0.025 rises; no expansion afterwards


def test_plain_rule_does_not_expand():
    assert ML.step(line(1.4), -5.0, expand=False)[0] == 1.0


def test_stop_needs_both_the_likelihood_and_the_gradient_test():
    assert ML.converged(-100.0, -100.0 + 5e-6, 1e-6)          # 5e-8 relative and small gradient
    assert not ML.converged(-100.0, -100.0 + 5e-6, 1.3e-5)    # 51WMNS iteration 11: likelihood flat, gradient not
    assert not ML.converged(-100.0, -100.0 + 2e-5, 1e-9)      # 2e-7 relative
    H = np.array([[2.0, 0.0], [0.0, 4.0]])
    assert ML.nr_measure(np.array([2.0, 4.0]), H) == 2.0 + 4.0
