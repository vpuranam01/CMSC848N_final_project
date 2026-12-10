import json
import math

import numpy as np

from router.calibration.thresholds import _search_threshold
from router.cli.analyze_ablations import (
    cost_per_problem,
    escalate_by_group,
    group_thresholds,
    kept_risk_threshold,
    load_aware,
    pool_groups,
    retained_by_group,
)
from router.cli.analyze_cost import charge


def test_plain_rule_keeps_more_than_the_corrected_one():
    risks, failed = [0.1, 0.2, 0.3, 0.4], [False, False, True, True]
    # F/k over the kept prefix: 0/1, 0/2, 1/3, 2/4 -> 1/3 <= 0.34 is the last that fits
    assert kept_risk_threshold(risks, failed, 0.34, correction=0) == 0.3
    # (F+1)/(k+1): 1/2, 1/3, 2/4, 3/5 -> only k=2 fits
    assert kept_risk_threshold(risks, failed, 0.34, correction=1) == 0.2


def test_plain_rule_validates_tie_groups_whole():
    # risk <= 0.1 keeps all three tied points, 2 of which fail
    assert kept_risk_threshold([0.1, 0.1, 0.1], [False, True, True], 0.5) == -math.inf
    assert kept_risk_threshold([0.1, 0.1, 0.1], [False, True, True], 0.7) == 0.1
    assert kept_risk_threshold([], [], 0.2) == -math.inf


def test_corrected_rule_matches_calibration_search():
    rng = np.random.default_rng(0)
    for _ in range(50):
        r = np.round(rng.random(40), 1)   # many ties
        f = rng.random(40) < r
        for a in (0.1, 0.2, 0.4):
            assert kept_risk_threshold(r, f, a, correction=1) == _search_threshold(list(r), list(f), a)[0]


def test_group_thresholds_fall_back_to_global_for_small_groups():
    # group "a": 20 calib problems, failures only at the top -> its own threshold;
    # group "b": 3 problems -> the global threshold
    score = np.r_[np.linspace(0, 1, 20), [0.1, 0.5, 0.9]]
    fail = np.r_[np.zeros(14, bool), np.ones(6, bool), [False, True, True]]
    groups = np.array(["a"] * 20 + ["b"] * 3)
    taus, tau_global, own = group_thresholds(score, fail, groups, 0.2, min_calib_size=20)
    assert own == ["a"]
    assert taus["a"] == _search_threshold(list(score[:20]), list(fail[:20]), 0.2)[0] != tau_global
    assert taus["b"] == tau_global == _search_threshold(list(score), list(fail), 0.2)[0]


def test_escalate_by_group_uses_each_groups_threshold():
    taus = {"a": 0.5, "b": 0.2}
    esc = escalate_by_group(np.array([0.4, 0.4, 0.4, 0.6]), np.array(["a", "b", "new", "a"]), taus, default=0.3)
    assert esc.tolist() == [False, True, True, True]   # unseen group "new" uses the default


def test_retained_by_group():
    to_large = np.array([False, False, True, False, True])
    s_ok = np.array([True, False, False, True, True])
    groups = np.array(["a", "a", "a", "b", "c"])
    assert retained_by_group(to_large, s_ok, groups, ["a", "b", "c"]) == {"a": 0.5, "b": 0.0, "c": None}


def test_cost_per_problem_adds_up_to_charge():
    c_s, c_l, c_p = np.array([1.0, 1, 1, 1]), np.array([3.0, 3, 3, 3]), np.full(4, 0.25)
    to_large = np.array([True, True, False, False])
    small_ran = np.array([True, False, True, True])   # problem 0: cascade, problem 1: straight to the 7B
    probed = np.ones(4, bool)
    per = cost_per_problem(to_large, small_ran, c_s, c_l, probed, c_p)
    assert per.tolist() == [4.0, 3.25, 1.0, 1.0]
    assert per.sum() == charge(to_large, small_ran, c_s, c_l, probed, c_p)


def test_pool_groups_maps_mbpp_plus_to_original_mbpp_labels():
    g = pool_groups(["HumanEval/0", "MbppPlus/11", "Mbpp/11", "MbppPlus/2"])
    assert g[1] == g[2] != "other"   # MBPP+ task 11 = original MBPP task 11
    assert g[0] != "other"
    assert g[3] == "other"           # MBPP 1-10 are few-shot examples, never labeled


def test_load_aware_reads_both_policies_and_counts_discordant_requests(tmp_path):
    res = lambda p, t, lat: {"overall_pass_rate": p, "pct_to_large": t, "latency_p95_s": lat, "live": {"n_sent": 2}}
    live = {"n_test_items": 2, "group_source": "reference", "config": {"benchmark": "humaneval+mbpp"},
            "results": {"low": {"group_threshold": res(0.5, 0.5, 1.0),
                                "group_threshold_load_aware": res(1.0, 1.0, 2.0)}}}
    (tmp_path / "live_report.json").write_text(json.dumps(live))
    req = lambda pol, slot, kind, passed: {"pattern": "low", "policy": pol, "slot": slot, "task_id": f"t{slot}",
                                           "kind": kind, "passed": passed,
                                           "routed_to": "small" if kind == "none" else "large"}
    rows = [req("group_threshold", 0, "required", True), req("group_threshold", 1, "none", False),
            req("group_threshold_load_aware", 0, "required", True),
            req("group_threshold_load_aware", 1, "optional", True)]
    (tmp_path / "live_requests.jsonl").write_text("\n".join(map(json.dumps, rows)) + "\n")
    out = load_aware(tmp_path / "live_report.json", tmp_path / "missing.json")
    low = out["live"]["low"]
    assert low["B"] == {"pass": 0.5, "to_large": 0.5, "latency_p95_s": 1.0} and low["A"]["pass"] == 1.0
    assert low["same_request_stream"] and low["optional_escalations_A"] == 1
    assert (low["only_A_passed"], low["only_B_passed"], low["discordant_same_model"]) == (1, 0, 0)
    assert "simulator" not in out
