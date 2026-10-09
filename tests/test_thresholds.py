import math

from CMSC848N_final_project.src.router.calibration.thresholds import calibrate_global_threshold, calibrate_group_thresholds


def test_global_threshold_controls_corrected_risk():
    # 20 points: risk increases with index, failures only among the
    # highest-risk half -- keeping the low-risk half on the small model
    # should be certifiably safe for a loose target.
    risks = [i / 20 for i in range(20)]
    failed = [False] * 10 + [True] * 10
    result = calibrate_global_threshold(risks, failed, target_risk=0.3)
    assert result.threshold > -math.inf
    assert result.achieved_risk <= 0.3
    # Everything kept at/under the threshold must come from the low-risk half.
    kept = [f for r, f in zip(risks, failed, strict=True) if r <= result.threshold]
    assert sum(kept) / len(kept) < 0.3


def test_tied_risk_scores_are_validated_as_a_whole_group():
    # Regression test for a real bug: with three identically-scored points
    # (risk=0.1) where 2 of 3 fail, "keep small if risk <= tau" at
    # deployment retains ALL three once tau=0.1 is chosen -- there is no
    # way to keep only one of them. An earlier version validated the bound
    # against only the first (stably-sorted) point in the tie group,
    # reporting achievable risk 0.5 and picking tau=0.1, when the true
    # retained-set risk at that tau is actually 2/3 (corrected 0.75) --
    # well above the 0.5 target. The fix must refuse this threshold.
    result = calibrate_global_threshold([0.1, 0.1, 0.1], [False, True, True], target_risk=0.5)
    assert result.threshold == -math.inf


def test_tied_risk_scores_allow_threshold_when_tie_group_risk_is_acceptable():
    # Same tie-group mechanics, but with a loose enough target that
    # keeping the whole 3-point group (2/3 failures, corrected 0.75) is
    # fine. Threshold must equal the tied value, not something stricter.
    result = calibrate_global_threshold([0.1, 0.1, 0.1], [False, True, True], target_risk=0.8)
    assert result.threshold == 0.1
    assert result.achieved_risk == 0.75


def test_no_calibration_data_escalates_everything():
    result = calibrate_global_threshold([], [], target_risk=0.1)
    assert result.threshold == -math.inf
    assert result.n_calib == 0


def test_very_strict_target_with_little_data_escalates_everything():
    # k=1 at best gives corrected risk (0+1)/2 = 0.5, which can't satisfy
    # target_risk=0.01 no matter what -- this must come back as -inf, not
    # a falsely confident threshold.
    result = calibrate_global_threshold([0.1], [False], target_risk=0.01)
    assert result.threshold == -math.inf


def test_group_thresholds_fall_back_to_global_when_sparse():
    group_risks = {
        "dynamic_programming": [i / 50 for i in range(50)],
        "arrays_strings": [0.1, 0.2],  # too few examples (< min_calib_size)
    }
    group_failed = {
        "dynamic_programming": [i >= 40 for i in range(50)],  # fails only at high risk
        "arrays_strings": [False, False],
    }
    results = calibrate_group_thresholds(
        group_risks, group_failed, target_risk=0.2, min_calib_size=20
    )
    assert results["dynamic_programming"].fallback_to_global is False
    assert results["arrays_strings"].fallback_to_global is True
    # The sparse group's threshold should exactly match the pooled global one.
    pooled_risks = group_risks["dynamic_programming"] + group_risks["arrays_strings"]
    pooled_failed = group_failed["dynamic_programming"] + group_failed["arrays_strings"]
    global_result = calibrate_global_threshold(pooled_risks, pooled_failed, target_risk=0.2)
    assert results["arrays_strings"].threshold == global_result.threshold


def test_per_group_target_risk_dict_supported():
    group_risks = {"a": [i / 30 for i in range(30)], "b": [i / 30 for i in range(30)]}
    group_failed = {
        "a": [i >= 25 for i in range(30)],
        "b": [i >= 25 for i in range(30)],
    }
    results = calibrate_group_thresholds(
        group_risks, group_failed, target_risk={"a": 0.5, "b": 0.05}, min_calib_size=5
    )
    # A looser budget for "a" should permit a threshold at least as high as "b"'s.
    assert results["a"].threshold >= results["b"].threshold
