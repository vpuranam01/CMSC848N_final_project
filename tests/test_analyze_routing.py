import numpy as np

from router.cli.analyze_routing import (
    defines_function,
    finite_keep,
    oracle_curve,
    population_keep,
    quality_curve,
)


def test_quality_curve_endpoints_are_always_small_and_always_large():
    small = np.array([True, False, True, False])
    large = np.array([True, True, False, True])
    shares, passes = quality_curve(np.array([0.1, 0.9, 0.2, 0.8]), small, large, n_points=5)
    assert shares[0] == 0 and passes[0] == small.mean()
    assert shares[-1] == 1 and passes[-1] == large.mean()
    # perfect scores escalate the two small failures first -> 100% at half share
    assert passes[2] == 1.0


def test_oracle_curve_reaches_best_possible():
    small = np.array([True, False, False, True])
    large = np.array([False, True, False, True])
    _, passes = oracle_curve(small, large, n_points=5)
    assert passes.max() == 0.75  # only the both-fail problem is unsolvable


def test_defines_function_handles_defs_lambdas_and_renames():
    assert defines_function("def f(x):\n    return x", "f")
    assert defines_function("f = lambda x: x", "f")
    assert defines_function("from math import gcd as f", "f")
    assert not defines_function("def g(x):\n    return x", "f")
    assert defines_function("def f(x)\n    return x", "f")  # syntax error -> regex fallback


def test_feasibility_more_auc_keeps_more_and_tiny_calibration_is_infeasible():
    assert population_keep(0.9, 0.44, 0.2) > population_keep(0.7, 0.44, 0.2) > 0
    assert finite_keep(0.9, 3, 0.44, 0.2, reps=50)["p_infeasible"] == 1.0  # k<=3 can never reach 0.2
