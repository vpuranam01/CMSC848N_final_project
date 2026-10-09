import pytest

from CMSC848N_final_project.src.router.data.types import Problem
from CMSC848N_final_project.src.router.evaluation.dataset import build_eval_items
from CMSC848N_final_project.src.router.storage.records import RunRecord

PROBLEMS = [
    Problem(
        task_id="t1",
        prompt="Solve this dp problem",
        canonical_solution="",
        test="",
        entry_point="f",
        tags=["dp"],
    ),
    Problem(
        task_id="t2",
        prompt="Solve this untagged problem",
        canonical_solution="",
        test="",
        entry_point="f",
        tags=[],
    ),
    Problem(
        task_id="t3",
        prompt="Solve this incomplete problem",
        canonical_solution="",
        test="",
        entry_point="f",
        tags=[],
    ),
]


def _rec(task_id, model_name, passed, latency=1.0):
    return RunRecord(
        task_id=task_id,
        tags=[],
        model_name=model_name,
        model_id=f"mock-{model_name}",
        prompt_text="x",
        raw_response="y",
        extracted_code="z",
        passed=passed,
        score_reason="ok" if passed else "runtime error",
        latency_s=latency,
        timestamp="2026-01-01T00:00:00+00:00",
    )


RECORDS = [
    _rec("t1", "small", False, 1.0),
    _rec("t1", "large", True, 2.0),
    _rec("t2", "small", True, 0.5),
    _rec("t2", "large", True, 1.5),
    # t3 only has a "small" record -- incomplete, should be skipped.
    _rec("t3", "small", False, 1.0),
]


def test_builds_one_item_per_fully_covered_problem():
    items = build_eval_items(PROBLEMS, RECORDS)
    assert {i.task_id for i in items} == {"t1", "t2"}


def test_true_group_set_from_tags_when_present():
    items = {i.task_id: i for i in build_eval_items(PROBLEMS, RECORDS)}
    assert items["t1"].true_group == "dynamic_programming"
    assert items["t2"].true_group is None


def test_pass_fail_and_latency_carried_through():
    items = {i.task_id: i for i in build_eval_items(PROBLEMS, RECORDS)}
    t1 = items["t1"]
    assert t1.small_passed is False
    assert t1.large_passed is True
    assert t1.small_latency_s == 1.0
    assert t1.large_latency_s == 2.0


def test_incomplete_problem_skipped():
    items = build_eval_items(PROBLEMS, RECORDS)
    assert "t3" not in {i.task_id for i in items}


# Regression tests for a real bug: build_eval_items used to silently keep
# only the LAST RunRecord for a (task_id, model_name) pair, discarding
# earlier samples (e.g. from samples_per_problem > 1) with no warning.
DUPLICATE_RECORDS = [
    _rec("t1", "small", True, 1.0),   # first "small" sample: passed
    _rec("t1", "small", False, 3.0),  # second "small" sample: failed
    _rec("t1", "large", True, 2.0),
]


def test_duplicate_records_raise_by_default():
    with pytest.raises(ValueError, match="RunRecords found"):
        build_eval_items(PROBLEMS, DUPLICATE_RECORDS)


def test_duplicate_records_first_policy():
    items = {i.task_id: i for i in build_eval_items(PROBLEMS, DUPLICATE_RECORDS, on_duplicate="first")}
    assert items["t1"].small_passed is True
    assert items["t1"].small_latency_s == 1.0


def test_duplicate_records_last_policy():
    items = {i.task_id: i for i in build_eval_items(PROBLEMS, DUPLICATE_RECORDS, on_duplicate="last")}
    assert items["t1"].small_passed is False
    assert items["t1"].small_latency_s == 3.0


def test_duplicate_records_majority_vote_policy():
    # 1 pass / 1 fail among the two "small" samples -> not a majority, so False.
    items = {
        i.task_id: i
        for i in build_eval_items(PROBLEMS, DUPLICATE_RECORDS, on_duplicate="majority_vote")
    }
    t1 = items["t1"]
    assert t1.small_passed is False
    assert t1.small_latency_s == 2.0  # mean of 1.0 and 3.0


# Regression test for a real bug: a model-call failure (timeout, connection
# error) was recorded with passed=False to avoid crashing the run, but
# build_eval_items then treated it as an ordinary coding failure with no
# way to tell the two apart -- contaminating risk training, calibration,
# and every quality metric with infrastructure noise rather than real
# signal about the model's coding ability.
CALL_ERROR_RECORDS = [
    _rec("t1", "small", False, 120.0),
    _rec("t1", "large", True, 2.0),
]
CALL_ERROR_RECORDS[0].call_error = "timeout after 120s"


def test_call_error_excluded_by_default():
    items = build_eval_items(PROBLEMS, CALL_ERROR_RECORDS)
    assert "t1" not in {i.task_id for i in items}


def test_call_error_included_when_disabled():
    items = {
        i.task_id: i
        for i in build_eval_items(PROBLEMS, CALL_ERROR_RECORDS, exclude_call_errors=False)
    }
    assert "t1" in items
    assert items["t1"].small_passed is False
