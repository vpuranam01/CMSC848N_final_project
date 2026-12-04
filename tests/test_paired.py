import numpy as np

from router.evaluation.paired import OutcomeAccumulator, at_budget, paired_bootstrap, random_at_budget


def test_accumulator_averages_over_splits_per_problem():
    acc = OutcomeAccumulator(4)
    acc.add("r", np.array([0, 1]), correct=np.array([1, 0]))
    acc.add("r", np.array([1, 2]), correct=np.array([1, 1]))
    m = acc.per_problem("r", "correct")
    assert m[0] == 1 and m[1] == 0.5 and m[2] == 1
    assert np.isnan(m[3])   # never tested


def test_paired_bootstrap_clear_and_null_differences():
    rng = np.random.default_rng(0)
    b = rng.random(400) < 0.6
    clear = paired_bootstrap((b | (rng.random(400) < 0.5)).astype(float), b.astype(float))
    assert clear["diff"] > 0 and clear["excludes_zero"] and clear["lo"] <= clear["diff"] <= clear["hi"]
    same = paired_bootstrap(b.astype(float), b.astype(float))
    assert same["diff"] == 0 and not same["excludes_zero"]


def test_paired_bootstrap_drops_untested_problems():
    a = np.array([1.0, 0.0, np.nan, 1.0])
    b = np.array([0.0, 0.0, 1.0, np.nan])
    r = paired_bootstrap(a, b, reps=200)
    assert r["n"] == 2 and r["diff"] == 0.5


def test_at_budget_and_random():
    S = np.array([True, False, True, False])
    L = np.array([True, True, False, True])
    c, t = at_budget(np.array([0.1, 0.9, 0.2, 0.8]), S, L, 0.5)
    assert t.tolist() == [False, True, False, True]
    assert c.tolist() == [True, True, True, True]
    c, t = random_at_budget(S, L, 0.5)
    assert np.allclose(c, 0.5 * S + 0.5 * L) and np.allclose(t, 0.5)
