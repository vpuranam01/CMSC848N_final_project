from CMSC848N_final_project.src.router.routing.load_aware import EscalationKind
from CMSC848N_final_project.src.router.simulation.engine import SimRequest, run_simulation


def _req(idx, arrival, escalate_required, large_latency, risk=0.5, small_latency=1.0,
         small_passed=False, large_passed=True):
    return SimRequest(
        idx=idx,
        arrival_time=arrival,
        risk=risk,
        escalate_required=escalate_required,
        small_latency_s=small_latency,
        large_latency_s=large_latency,
        small_passed=small_passed,
        large_passed=large_passed,
    )


def test_queue_depth_is_time_weighted_not_snapshot_averaged():
    # Regression test for a real bug: one request held at depth=1 for a
    # full 100s, with only two instant snapshots recorded (depth=1 right
    # after enqueue, depth=0 right after dequeue). An unweighted average
    # over those two snapshots gives 0.5, which is wrong -- the queue was
    # actually AT depth 1 for the entire 100 seconds and at depth 0 for a
    # single instant, so the time-weighted average/p95 must both be ~1.0.
    outcomes, metrics = run_simulation([_req(0, 0.0, True, large_latency=100.0)], concurrency=1)
    assert outcomes[0].total_latency_s == 100.0
    assert metrics.avg_queue_depth == 1.0
    assert metrics.p95_queue_depth == 1.0
    assert metrics.gpu_utilization == 1.0


def test_queue_depth_covers_full_horizon_including_trailing_idle_gap():
    # Regression test for a real bug: one request occupies the queue from
    # t=10 to t=20 (large_latency=10). A second, non-escalated request then
    # arrives at t=30 and is served instantly by the small model -- it
    # never touches the queue, but DOES advance sim_end to 30. An earlier
    # version only accumulated queue_depth_segments between consecutive
    # depth-CHANGING events, so the idle gap from t=20 (last departure) to
    # t=30 (last processed event, at depth 0) was silently dropped from the
    # duration total -- reporting avg depth 1*10/10=1.0 instead of the
    # correct (1*10 + 0*20)/30 = 1/3 over the full 0-30s horizon.
    reqs = [
        _req(0, 10.0, True, large_latency=10.0),
        _req(1, 30.0, False, large_latency=1.0, small_latency=0.1),
    ]
    # target_depth=0 blocks optional escalation entirely, so request 1
    # (not required) is guaranteed to stay on the small model -- otherwise
    # the default target_depth=4 would let it through as an OPTIONAL
    # escalation (queue depth 0 < 4), which is not what this test is about.
    _, metrics = run_simulation(reqs, concurrency=1, target_depth=0)
    assert abs(metrics.avg_queue_depth - (1.0 / 3.0)) < 1e-9
    assert abs(metrics.gpu_utilization - (1.0 / 3.0)) < 1e-9


def test_single_required_request_starts_immediately():
    outcomes, metrics = run_simulation([_req(0, 0.0, True, 5.0)], concurrency=1, target_depth=4)
    o = outcomes[0]
    assert o.escalated is True
    assert o.kind == EscalationKind.REQUIRED
    assert o.wait_time_s == 0.0
    assert o.total_latency_s == 5.0
    assert o.passed is True
    assert metrics.n_required == 1
    assert metrics.n_optional == 0


def test_non_escalated_request_uses_small_model_result_instantly():
    req = _req(0, 0.0, False, large_latency=5.0, small_latency=0.3, small_passed=True)
    # target_depth=0 means even optional escalation is never admitted.
    outcomes, metrics = run_simulation([req], concurrency=1, target_depth=0)
    o = outcomes[0]
    assert o.escalated is False
    assert o.kind == EscalationKind.NONE
    assert o.total_latency_s == 0.3
    assert o.passed is True
    assert metrics.n_escalated == 0


def test_required_request_jumps_ahead_of_already_waiting_optional():
    # A occupies the single server from t=0..5. B (optional) arrives at
    # t=1 and waits. C (required) arrives at t=2 and must be served
    # before B once the server frees up at t=5, even though B arrived
    # earlier and was already waiting.
    reqs = [
        _req(0, 0.0, True, large_latency=5.0),               # A
        _req(1, 1.0, False, large_latency=2.0),               # B (optional)
        _req(2, 2.0, True, large_latency=3.0),                # C (required)
    ]
    outcomes, metrics = run_simulation(reqs, concurrency=1, target_depth=5)
    by_idx = {o.idx: o for o in outcomes}

    assert by_idx[0].wait_time_s == 0.0
    assert by_idx[0].total_latency_s == 5.0

    # C starts right when A departs (t=5): wait = 5 - 2 = 3, total = 8 - 2 = 6.
    assert by_idx[2].wait_time_s == 3.0
    assert by_idx[2].total_latency_s == 6.0
    assert by_idx[2].kind == EscalationKind.REQUIRED

    # B only starts after C departs (t=8): wait = 8 - 1 = 7, total = 10 - 1 = 9.
    assert by_idx[1].wait_time_s == 7.0
    assert by_idx[1].total_latency_s == 9.0
    assert by_idx[1].kind == EscalationKind.OPTIONAL

    assert metrics.n_required == 2
    assert metrics.n_optional == 1


def test_optional_escalation_rejected_once_queue_at_target_depth():
    # First optional request fills the queue to target_depth=1; a second
    # optional request arriving while it's still in service must be
    # rejected and fall back to the small model.
    reqs = [
        _req(0, 0.0, False, large_latency=10.0, small_passed=False),
        _req(1, 1.0, False, large_latency=10.0, small_latency=0.2, small_passed=True),
    ]
    outcomes, metrics = run_simulation(reqs, concurrency=1, target_depth=1)
    by_idx = {o.idx: o for o in outcomes}
    assert by_idx[0].escalated is True
    assert by_idx[1].escalated is False
    assert by_idx[1].total_latency_s == 0.2
    assert by_idx[1].passed is True
    assert metrics.n_optional == 1
    assert metrics.n_escalated == 1


def test_optional_requests_served_by_descending_risk_not_arrival_order():
    # A (required) occupies the server t=0..5. B (optional, low risk)
    # arrives at t=1; C (optional, high risk) arrives at t=2. Per the
    # proposal, optional escalations are prioritized by predicted failure
    # risk -- so once the server frees at t=5, C (risk 0.9) should start
    # before B (risk 0.2), even though B arrived first.
    reqs = [
        _req(0, 0.0, True, large_latency=5.0),
        _req(1, 1.0, False, large_latency=2.0, risk=0.2),   # B, low risk
        _req(2, 2.0, False, large_latency=1.0, risk=0.9),   # C, high risk
    ]
    outcomes, _ = run_simulation(reqs, concurrency=1, target_depth=5)
    by_idx = {o.idx: o for o in outcomes}

    # C starts at t=5 (wait=3, total=4), B only after C departs at t=6 (wait=5, total=7).
    assert by_idx[2].wait_time_s == 3.0
    assert by_idx[2].total_latency_s == 4.0
    assert by_idx[1].wait_time_s == 5.0
    assert by_idx[1].total_latency_s == 7.0


def test_metrics_are_well_formed():
    reqs = [
        _req(0, 0.0, True, large_latency=2.0),
        _req(1, 0.5, False, large_latency=1.0, small_latency=0.5),
        _req(2, 3.0, True, large_latency=1.5),
    ]
    _, metrics = run_simulation(reqs, concurrency=2, target_depth=4)
    assert 0.0 <= metrics.gpu_utilization <= 1.0
    assert metrics.throughput_per_s >= 0.0
    assert metrics.avg_queue_depth >= 0.0
    assert metrics.p95_queue_depth >= metrics.avg_queue_depth - 1e-9
    assert metrics.latency_p95_s >= metrics.latency_p50_s - 1e-9
    assert metrics.n_requests == 3


def test_empty_request_list_raises():
    import pytest

    with pytest.raises(ValueError):
        run_simulation([])
