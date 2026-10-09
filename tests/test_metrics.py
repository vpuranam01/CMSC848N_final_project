from CMSC848N_final_project.src.router.evaluation.dataset import EvalItem
from CMSC848N_final_project.src.router.evaluation.metrics import compute_metrics
from CMSC848N_final_project.src.router.routing.load_aware import EscalationKind
from CMSC848N_final_project.src.router.simulation.engine import SimMetrics, SimOutcome

# 4 items: 2 "dp" (one escalated-and-wrong-call, one correctly kept small),
# 2 "arrays" (one missed escalation, one unnecessary escalation).
ITEMS = [
    EvalItem("t0", "x", None, small_passed=False, large_passed=True, small_latency_s=1, large_latency_s=1),  # dp
    EvalItem("t1", "x", None, small_passed=True, large_passed=True, small_latency_s=1, large_latency_s=1),   # dp
    EvalItem("t2", "x", None, small_passed=False, large_passed=False, small_latency_s=1, large_latency_s=1),  # arrays
    EvalItem("t3", "x", None, small_passed=True, large_passed=True, small_latency_s=1, large_latency_s=1),   # arrays
]
GROUPS = ["dp", "dp", "arrays", "arrays"]
ITEM_ORDER = [0, 1, 2, 3]  # identity: slot i -> item i

OUTCOMES = [
    # t0: dp, escalated (required), small would've failed -> correctly escalated, passes via large.
    SimOutcome(idx=0, escalated=True, kind=EscalationKind.REQUIRED, wait_time_s=0, total_latency_s=1, passed=True),
    # t1: dp, escalated anyway (e.g. optional) but small would've passed -> UNNECESSARY escalation.
    SimOutcome(idx=1, escalated=True, kind=EscalationKind.OPTIONAL, wait_time_s=0, total_latency_s=1, passed=True),
    # t2: arrays, stayed small, and small fails -> MISSED escalation, final outcome fails.
    SimOutcome(idx=2, escalated=False, kind=EscalationKind.NONE, wait_time_s=0, total_latency_s=1, passed=False),
    # t3: arrays, stayed small, small passes -> fine, no issue.
    SimOutcome(idx=3, escalated=False, kind=EscalationKind.NONE, wait_time_s=0, total_latency_s=1, passed=True),
]

SIM_METRICS = SimMetrics(
    n_requests=4, n_required=1, n_optional=1, n_escalated=2,
    gpu_utilization=0.5, throughput_per_s=0.2, avg_queue_depth=0.3,
    p95_queue_depth=1.0, latency_p50_s=1.0, latency_p95_s=1.0,
)


def test_overall_pass_rate_and_delta():
    result = compute_metrics(OUTCOMES, SIM_METRICS, ITEMS, ITEM_ORDER, GROUPS, always_large_pass_rate=0.9)
    assert result.overall_pass_rate == 0.75  # 3 of 4 passed
    assert abs(result.pass_rate_delta_vs_always_large - (0.75 - 0.9)) < 1e-9


def test_final_outcome_failure_rates_and_worst_group():
    result = compute_metrics(OUTCOMES, SIM_METRICS, ITEMS, ITEM_ORDER, GROUPS)
    assert result.final_outcome_failure_rate["dp"] == 0.0        # both dp outcomes passed (via large)
    assert result.final_outcome_failure_rate["arrays"] == 0.5     # 1 of 2 arrays outcomes failed
    assert result.worst_group_final_failure_rate == 0.5


def test_small_retained_failure_rate_is_a_different_quantity_than_final_outcome():
    # Both dp items (t0, t1) were escalated -- dp has ZERO items retained on
    # the small model, so its small_retained_failure_rate must be None, even
    # though its final_outcome_failure_rate is a well-defined 0.0. These are
    # genuinely different quantities (see metrics.py docstring): the
    # calibrated threshold only ever bounds the retained rate, never the
    # final outcome rate (which also depends on the large model's own
    # failures on escalated items).
    result = compute_metrics(OUTCOMES, SIM_METRICS, ITEMS, ITEM_ORDER, GROUPS)
    assert result.small_retained_failure_rate["dp"] is None
    # arrays: t2 retained+failed, t3 retained+passed -> 1/2.
    assert result.small_retained_failure_rate["arrays"] == 0.5
    assert result.worst_group_small_retained_failure_rate == 0.5


def test_missed_and_unnecessary_escalations():
    result = compute_metrics(OUTCOMES, SIM_METRICS, ITEMS, ITEM_ORDER, GROUPS)
    assert result.missed_escalations == 1       # t2
    assert result.unnecessary_escalations == 1  # t1


def test_pct_to_large_matches_sim_metrics():
    result = compute_metrics(OUTCOMES, SIM_METRICS, ITEMS, ITEM_ORDER, GROUPS)
    assert result.pct_to_large == 0.5  # 2 of 4 escalated


def test_group_budget_violations_counted():
    result = compute_metrics(
        OUTCOMES, SIM_METRICS, ITEMS, ITEM_ORDER, GROUPS,
        group_risk_budget={"dp": 0.1, "arrays": 0.1},
    )
    # arrays' retained failure rate (0.5) exceeds its 0.1 budget; dp has no
    # retained items at all (None), so it's skipped rather than counted as
    # "within budget" or "violating" it.
    assert result.n_groups_exceeding_budget == 1


def test_system_metrics_pass_through_from_sim_metrics():
    result = compute_metrics(OUTCOMES, SIM_METRICS, ITEMS, ITEM_ORDER, GROUPS)
    assert result.gpu_utilization == SIM_METRICS.gpu_utilization
    assert result.throughput_per_s == SIM_METRICS.throughput_per_s
    assert result.latency_p95_s == SIM_METRICS.latency_p95_s
