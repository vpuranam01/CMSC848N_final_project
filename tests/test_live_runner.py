import threading
import time

import pytest

from router.config import ModelConfig
from router.live.metrics import live_to_sim
from router.live.runner import LiveRequest, optional_priority, run_live_policy
from router.live.telemetry import parse_vllm_queue_gauges, server_root
from router.models.base import GenerationResult, ModelClient
from router.routing.load_aware import EscalationKind


class SleepyClient(ModelClient):
    """Answers after `delay_s`, recording every call's prompt and priority."""

    def __init__(self, name: str, delay_s: float, fail: bool = False):
        super().__init__(ModelConfig(name=name, model_id=name, backend="mock"))
        self.delay_s = delay_s
        self.fail = fail
        self.calls: list[tuple[str, int | None]] = []
        self._lock = threading.Lock()

    def generate(self, prompt: str, priority: int | None = None) -> GenerationResult:
        with self._lock:
            self.calls.append((prompt, priority))
        if self.fail:
            raise RuntimeError("boom")
        time.sleep(self.delay_s)
        return GenerationResult(text=f"{self.config.name}:{prompt}", latency_s=self.delay_s)


def _reqs(arrivals, required, risks=None):
    risks = risks or [0.1] * len(arrivals)
    return [
        LiveRequest(slot=i, item_idx=i % 2, arrival_s=a, risk=r, escalate_required=q)
        for i, (a, q, r) in enumerate(zip(arrivals, required, risks))
    ]


PROMPTS = ["p0", "p1"]


def test_threshold_policy_routes_by_required_flag_only():
    small, large = SleepyClient("small", 0.05), SleepyClient("large", 0.05)
    out = run_live_policy(
        _reqs([0.0, 0.01, 0.02], [True, False, True]), PROMPTS, small, large, target_depth=0
    )
    assert [r.routed_to for r in out.results] == ["large", "small", "large"]
    assert [r.kind for r in out.results] == [
        EscalationKind.REQUIRED, EscalationKind.NONE, EscalationKind.REQUIRED,
    ]
    assert len(large.calls) == 2 and len(small.calls) == 1
    assert not out.timed_out_slots


def test_requests_are_sent_at_their_arrival_times_not_all_at_once():
    small, large = SleepyClient("small", 0.0), SleepyClient("large", 0.0)
    out = run_live_policy(_reqs([0.0, 0.3], [False, False]), PROMPTS, small, large, target_depth=0)
    assert out.results[1].sent_s >= 0.29
    assert all(abs(r.dispatch_lag_s) < 0.1 for r in out.results)


def test_load_aware_optional_escalation_respects_inflight_depth():
    # Large is slow, so the first optional request is still in flight when
    # the second arrives: with target_depth=1 the second must stay small.
    small, large = SleepyClient("small", 0.01), SleepyClient("large", 0.5)
    out = run_live_policy(_reqs([0.0, 0.05], [False, False]), PROMPTS, small, large, target_depth=1)
    assert [r.routed_to for r in out.results] == ["large", "small"]
    assert out.results[0].kind == EscalationKind.OPTIONAL
    assert out.results[1].large_inflight_at_arrival == 1


def test_required_escalation_ignores_queue_depth():
    small, large = SleepyClient("small", 0.01), SleepyClient("large", 0.5)
    out = run_live_policy(_reqs([0.0, 0.05], [True, True]), PROMPTS, small, large, target_depth=1)
    assert [r.routed_to for r in out.results] == ["large", "large"]
    assert out.results[1].large_inflight_at_arrival == 1


def test_priority_only_sent_to_large_and_orders_required_first():
    small, large = SleepyClient("small", 0.0), SleepyClient("large", 0.3)
    out = run_live_policy(
        _reqs([0.0, 0.01, 0.02], [True, False, False], risks=[0.9, 0.8, 0.2]),
        PROMPTS, small, large, target_depth=2, use_priority=True,
    )
    assert [r.routed_to for r in out.results] == ["large", "large", "small"]
    assert large.calls[0][1] == 0
    assert large.calls[1][1] == optional_priority(0.8) > 0
    assert small.calls[0][1] is None
    assert optional_priority(0.9) < optional_priority(0.2)  # higher risk served first


def test_client_exception_becomes_error_result_not_a_hang():
    small, large = SleepyClient("small", 0.0, fail=True), SleepyClient("large", 0.0)
    out = run_live_policy(_reqs([0.0], [False]), PROMPTS, small, large, target_depth=0, drain_timeout_s=5)
    assert len(out.results) == 1
    assert not out.results[0].generation.ok


def test_live_to_sim_metrics():
    small, large = SleepyClient("small", 0.01), SleepyClient("large", 0.2)
    out = run_live_policy(_reqs([0.0, 0.05, 0.1], [True, False, True]), PROMPTS, small, large, target_depth=0)
    for r in out.results:
        r.passed = r.routed_to == "large"
    with pytest.raises(ValueError):
        out.results[0].passed = None
        live_to_sim(out)
    out.results[0].passed = True
    outcomes, m = live_to_sim(out)
    assert m.n_requests == 3 and m.n_required == 2 and m.n_escalated == 2
    assert 0.5 < m.gpu_utilization <= 1.0  # large busy most of the run
    assert m.avg_queue_depth > 0
    assert m.latency_p95_s >= 0.2
    assert [o.passed for o in outcomes] == [True, False, True]


def test_parse_vllm_queue_gauges_sums_label_sets_and_ignores_other_metrics():
    text = (
        "# HELP vllm:num_requests_running Number of requests running\n"
        'vllm:num_requests_running{model_name="a",engine="0"} 3.0\n'
        'vllm:num_requests_running{model_name="a",engine="1"} 2.0\n'
        'vllm:num_requests_waiting{model_name="a"} 7.0\n'
        'vllm:num_requests_swapped{model_name="a"} 9.0\n'
    )
    assert parse_vllm_queue_gauges(text) == {"running": 5.0, "waiting": 7.0}


def test_server_root_strips_v1():
    assert server_root("http://127.0.0.1:8001/v1") == "http://127.0.0.1:8001"
    assert server_root("http://h:1/v1/") == "http://h:1"
