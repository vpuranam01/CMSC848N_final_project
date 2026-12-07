import json

import numpy as np

from router.cli.analyze_apps import one_split, summarize, hidden_tests_without_samples
from router.data.types import Problem

STATEMENT = """Add two numbers.

-----Examples-----
Input
1 2

Output
3

Input
5 5

Output
10
"""


def _problem(inputs, outputs):
    return Problem(task_id="APPS/test-0001", prompt=STATEMENT, canonical_solution="print(sum(map(int, input().split())))",
                   test=json.dumps({"inputs": inputs, "outputs": outputs}), entry_point="",
                   tags=["introductory"], benchmark="apps", timeout_s=4.0)


def test_sample_inputs_are_removed_from_hidden_tests():
    p = _problem(["1 2\n", "7 8\n", "  5   5 \n", "0 0\n"], ["3\n", "15\n", "10\n", "0\n"])
    ins, outs = hidden_tests_without_samples(p)
    assert ins == ["7 8\n", "0 0\n"]
    assert outs == ["15\n", "0\n"]


def test_no_tests_left_when_all_are_samples():
    p = _problem(["1 2\n", "5 5\n"], ["3\n", "10\n"])
    assert hidden_tests_without_samples(p) == ([], [])


def _synthetic(n=400, seed=0):
    rng = np.random.default_rng(seed)
    level = np.where(np.arange(n) % 4 == 0, "introductory", "interview")
    s_ok = rng.random(n) < np.where(level == "introductory", 0.6, 0.3)
    l_ok = s_ok | (rng.random(n) < 0.3)
    y = ~s_ok
    # hidden state that separates failures well on 2 "layers"
    H = rng.normal(size=(n, 2, 8)).astype(np.float32)
    H[:, :, 0] += 2.5 * y[:, None]
    flag = y & (rng.random(n) < 0.7)          # catches 70% of failures, no false alarms
    return {"level": level, "s_ok": s_ok, "l_ok": l_ok, "y": y, "flag": flag,
            "frac_failed": flag.astype(float), "n_ex": np.ones(n, int),
            "H": H, "layers": [7, 14], "learned": None}


def test_one_split_reports_every_router_per_level():
    res = one_split(0, _synthetic(), alpha=0.2, min_calib=20)
    names = set(res["routers"])
    assert {"always_small", "always_large", "oracle", "example_check", "probe", "probe_by_level",
            "probe_then_check", "probe_then_check_by_level"} <= names
    for name in names:
        assert set(res["routers"][name]) == {"all", "introductory", "interview"}
    # the example check never flags a correct answer here, so it never escalates one
    ec = res["routers"]["example_check"]["all"]
    assert ec["pass"] >= res["routers"]["always_small"]["all"]["pass"]
    assert res["routers"]["oracle"]["all"]["pass"] >= res["routers"]["always_large"]["all"]["pass"]


def test_good_probe_keeps_problems_and_has_high_auc():
    res = one_split(1, _synthetic(seed=1), alpha=0.2, min_calib=20)
    p = res["routers"]["probe"]["all"]
    assert p["auc"] > 0.85
    assert p["to_large"] < 1.0
    assert res["info"]["level_thresholds"]["probe"]["introductory"]["how"] == "own"


def test_summarize_counts_splits_over_alpha():
    data = _synthetic()
    runs = [one_split(s, data, alpha=0.2, min_calib=20) for s in range(3)]
    s = summarize(runs, 0.2)
    assert s["always_small"]["all"]["splits_over_alpha"]["n_splits_with_kept"] == 3
    assert s["always_large"]["all"]["splits_over_alpha"]["n_splits_with_kept"] == 0
