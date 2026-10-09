from CMSC848N_final_project.src.router.evaluation.dataset import EvalItem
from CMSC848N_final_project.src.router.evaluation.failure_analysis import find_failure_examples
from CMSC848N_final_project.src.router.routing.load_aware import EscalationKind
from CMSC848N_final_project.src.router.simulation.engine import SimOutcome

ITEMS = [
    EvalItem("t0", "x", None, small_passed=False, large_passed=True, small_latency_s=1, large_latency_s=1),
    EvalItem("t1", "x", None, small_passed=False, large_passed=False, small_latency_s=1, large_latency_s=1),
    EvalItem("t2", "x", None, small_passed=True, large_passed=True, small_latency_s=1, large_latency_s=1),
    EvalItem("t3", "x", None, small_passed=False, large_passed=True, small_latency_s=1, large_latency_s=1),
    EvalItem("t5", "x", None, small_passed=True, large_passed=False, small_latency_s=1, large_latency_s=1),
]
GROUPS = ["dp", "dp", "arrays", "arrays", "arrays"]
ITEM_ORDER = [0, 1, 2, 3, 4]
RISKS = [0.9, 0.95, 0.1, 0.8, 0.6]

OUTCOMES = [
    # t0: escalated, large model fixes it -> no failure of either kind.
    SimOutcome(idx=0, escalated=True, kind=EscalationKind.REQUIRED, wait_time_s=0, total_latency_s=1, passed=True),
    # t1: escalated, large model ALSO fails, small would've failed too -> double failure.
    SimOutcome(idx=1, escalated=True, kind=EscalationKind.REQUIRED, wait_time_s=0, total_latency_s=1, passed=False),
    # t2: not escalated, small model passes -> fine.
    SimOutcome(idx=2, escalated=False, kind=EscalationKind.NONE, wait_time_s=0, total_latency_s=1, passed=True),
    # t3: not escalated, small model fails -> missed escalation.
    SimOutcome(idx=3, escalated=False, kind=EscalationKind.NONE, wait_time_s=0, total_latency_s=1, passed=False),
    # t5: escalated, large model fails, but small model WOULD have passed -> harmful escalation.
    SimOutcome(idx=4, escalated=True, kind=EscalationKind.OPTIONAL, wait_time_s=0, total_latency_s=1, passed=False),
]


def test_finds_missed_escalation():
    result = find_failure_examples(OUTCOMES, ITEMS, ITEM_ORDER, GROUPS, RISKS)
    missed_ids = {e.task_id for e in result["missed_escalations"]}
    assert missed_ids == {"t3"}


def test_finds_double_failure():
    result = find_failure_examples(OUTCOMES, ITEMS, ITEM_ORDER, GROUPS, RISKS)
    double_ids = {e.task_id for e in result["double_failures"]}
    assert double_ids == {"t1"}


def test_finds_harmful_escalation_separately_from_double_failure():
    # Regression test for a real bug: t1 (both models fail) and t5
    # (small would've passed, large failed after an unnecessary
    # escalation) used to land in the same "double_failures" bucket. These
    # are different: t1 is unavoidable (no policy fixes it); t5 is a
    # correctness regression the router actively caused.
    result = find_failure_examples(OUTCOMES, ITEMS, ITEM_ORDER, GROUPS, RISKS)
    assert {e.task_id for e in result["harmful_escalations"]} == {"t5"}
    assert {e.task_id for e in result["double_failures"]} == {"t1"}


def test_fixed_by_escalation_is_in_no_failure_bucket():
    result = find_failure_examples(OUTCOMES, ITEMS, ITEM_ORDER, GROUPS, RISKS)
    all_ids = {
        e.task_id
        for bucket in result.values()
        for e in bucket
    }
    assert "t0" not in all_ids
    assert "t2" not in all_ids


def test_missed_escalations_sorted_by_descending_risk():
    items = ITEMS + [
        EvalItem("t4", "x", None, small_passed=False, large_passed=True, small_latency_s=1, large_latency_s=1)
    ]
    groups = GROUPS + ["arrays"]
    risks = RISKS + [0.99]
    outcomes = OUTCOMES + [
        SimOutcome(idx=5, escalated=False, kind=EscalationKind.NONE, wait_time_s=0, total_latency_s=1, passed=False)
    ]
    result = find_failure_examples(outcomes, items, list(range(6)), groups, risks)
    assert [e.task_id for e in result["missed_escalations"]] == ["t4", "t3"]


def test_max_examples_caps_output():
    result = find_failure_examples(OUTCOMES, ITEMS, ITEM_ORDER, GROUPS, RISKS, max_examples=0)
    assert result["missed_escalations"] == []
    assert result["double_failures"] == []
    assert result["harmful_escalations"] == []
