import numpy as np

from router.cli.analyze_cost import charge, curve, wait_times

# 4 problems: the 1.5B costs 1 per call, the 7B costs 3 per call.
C_SMALL = np.array([1.0, 1.0, 1.0, 1.0])
C_LARGE = np.array([3.0, 3.0, 3.0, 3.0])
NONE = np.zeros(4, bool)
ALL = np.ones(4, bool)


def test_charge_counts_both_models_when_a_cascade_escalates():
    assert charge(NONE, ALL, C_SMALL, C_LARGE) == 4.0     # always small
    assert charge(ALL, NONE, C_SMALL, C_LARGE) == 12.0    # always large
    escalated = np.array([True, False, False, False])
    # cascade: 1.5B on all 4, then the 7B on the one it escalated
    assert charge(escalated, ALL, C_SMALL, C_LARGE) == 7.0
    # pre-generation router: the escalated problem skips the 1.5B
    assert charge(escalated, ~escalated, C_SMALL, C_LARGE) == 6.0
    # ... but a probe still read its prompt (cost 0.25); kept problems reuse that pass
    assert charge(escalated, ~escalated, C_SMALL, C_LARGE, ALL, np.full(4, 0.25)) == 6.25


def test_wait_adds_up_the_calls_that_ran():
    escalated = np.array([True, False, False, False])
    w = wait_times(escalated, ALL, ALL, C_SMALL, C_LARGE, check_s=0.5)
    assert list(w) == [4.5, 1.5, 1.5, 1.5]


def test_post_generation_curve_runs_the_small_model_everywhere():
    S = np.array([True, False, True, False])
    L = np.array([True, True, False, True])
    c = curve(np.array([0.1, 0.9, 0.2, 0.8]), S, L, {"t": C_SMALL}, {"t": C_LARGE}, pre=False, n_points=3)
    assert list(c["share"]) == [0.0, 0.5, 1.0]
    assert list(c["pass"]) == [0.5, 1.0, 0.75]
    # costs relative to always-large (12): 4, then 4 + 2*3, then 4 + 4*3
    assert np.allclose(c["t"], [4 / 12, 10 / 12, 16 / 12])


def test_pre_generation_curve_with_check_escalates_flagged_answers_too():
    S = np.array([True, False, True, False])
    L = np.array([True, True, False, True])
    flag = np.array([False, True, False, False])
    c = curve(np.array([0.1, 0.2, 0.3, 0.9]), S, L, {"t": C_SMALL}, {"t": C_LARGE}, pre=True, flag=flag, n_points=2)
    # share 0: example check alone -> problem 1 escalated after the 1.5B ran
    assert c["pass"][0] == 0.75 and np.isclose(c["t"][0], 7 / 12)
    # share 1: everything goes straight to the 7B, the 1.5B never runs
    assert c["pass"][1] == 0.75 and np.isclose(c["t"][1], 1.0)
