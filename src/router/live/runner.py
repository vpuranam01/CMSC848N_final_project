"""Live (wall-clock) execution of one routing policy against real model
servers -- proposal Step 4 under real concurrent load, as opposed to
`simulation.engine`, which replays recorded sequential latencies through a
modeled queue.

Each request is dispatched at its scheduled arrival time. The routing
decision uses the same pieces as the simulation:

* `escalate_required` comes from the policy's threshold rule (precomputed
  by the caller from `evaluation.baselines.BaselineSpec.compute_required`);
* the optional load-aware escalation uses `routing.load_aware.
  decide_with_load_awareness`, where the "large-model queue depth" is the
  number of requests this client currently has in flight to the large
  server (sent, not yet answered) -- the live analogue of the simulator's
  `busy + len(waiting)`.

Differences from the simulation that matter when comparing numbers:

* Queueing/batching happens inside vLLM, not in this client: every request
  is sent immediately at its arrival time. Required-before-optional
  priority is only enforced if the large server runs with
  `--scheduling-policy priority` and `use_priority=True` is passed here
  (vLLM's priority scheduler may also preempt running requests, unlike the
  simulator's non-preemptive queue).
* Pass/fail is re-scored from the live generation, so it can differ from
  the baseline label for the same problem (temperature > 0).
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from router.models.base import GenerationResult, ModelClient
from router.routing.load_aware import EscalationKind, QueueState, decide_with_load_awareness


@dataclass
class LiveRequest:
    slot: int
    """Position in the arrival stream (index into arrival_times)."""
    item_idx: int
    """Index into the caller's item/prompt lists backing this slot."""
    arrival_s: float
    """Scheduled send time, seconds after the run starts."""
    risk: float
    escalate_required: bool


@dataclass
class LiveResult:
    slot: int
    item_idx: int
    risk: float
    routed_to: str
    """"small" or "large"."""
    kind: EscalationKind
    arrival_s: float
    sent_s: float
    """When generate() actually started, seconds after run start (sent_s -
    arrival_s is client-side dispatch lag, which should stay near 0)."""
    finished_s: float
    large_inflight_at_arrival: int
    generation: GenerationResult
    passed: bool | None = None
    """Filled in by scoring after the timed run."""
    score_reason: str = ""

    @property
    def total_latency_s(self) -> float:
        """Scheduled arrival to response received."""
        return self.finished_s - self.arrival_s

    @property
    def dispatch_lag_s(self) -> float:
        return self.sent_s - self.arrival_s


@dataclass
class LiveRunOutput:
    results: list[LiveResult]
    duration_s: float
    """Run start until the last response arrived."""
    large_depth_segments: list[tuple[float, float]] = field(default_factory=list)
    """(in-flight depth, seconds held at that depth) over [0, duration_s]."""
    timed_out_slots: list[int] = field(default_factory=list)
    """Slots still unanswered when the drain timeout expired."""


def optional_priority(risk: float) -> int:
    """vLLM priority for an optional escalation: lower value is served
    first, required escalations use 0, and among optional ones higher risk
    goes first (matching the simulator's -risk ordering)."""
    return 1 + int(round((1.0 - min(max(risk, 0.0), 1.0)) * 1000))


def run_live_policy(
    requests: list[LiveRequest],
    prompts: list[str],
    small_client: ModelClient,
    large_client: ModelClient,
    target_depth: int,
    use_priority: bool = False,
    max_workers: int = 512,
    drain_timeout_s: float = 900.0,
    clock: Callable[[], float] = time.monotonic,
) -> LiveRunOutput:
    """Dispatch `requests` in real time and wait for all responses.

    `prompts[item_idx]` is the prompt text sent for a request. Calls never
    raise (ModelClient reports failures via GenerationResult.error), so a
    timed-out or failed call still yields a LiveResult.
    """
    ordered = sorted(requests, key=lambda r: r.arrival_s)
    lock = threading.Lock()
    queue = QueueState()
    depth_events: list[tuple[float, int]] = [(0.0, 0)]
    results: dict[int, LiveResult] = {}
    done = threading.Event()
    remaining = [len(ordered)]
    t0 = clock()

    def now() -> float:
        return clock() - t0

    def worker(req: LiveRequest, routed_to: str, kind: EscalationKind, depth_at_arrival: int) -> None:
        sent = now()
        client = large_client if routed_to == "large" else small_client
        priority = None
        if use_priority and routed_to == "large":
            priority = 0 if kind == EscalationKind.REQUIRED else optional_priority(req.risk)
        try:
            gen = client.generate(prompts[req.item_idx], priority=priority)
        except Exception as e:  # noqa: BLE001 -- a crashed call must not hang the run
            gen = GenerationResult(text="", latency_s=0.0, error=f"client exception: {e}")
        finished = now()
        with lock:
            if routed_to == "large":
                queue.dequeue()
                depth_events.append((finished, queue.depth))
            results[req.slot] = LiveResult(
                slot=req.slot,
                item_idx=req.item_idx,
                risk=req.risk,
                routed_to=routed_to,
                kind=kind,
                arrival_s=req.arrival_s,
                sent_s=sent,
                finished_s=finished,
                large_inflight_at_arrival=depth_at_arrival,
                generation=gen,
            )
            remaining[0] -= 1
            if remaining[0] == 0:
                done.set()

    if not ordered:
        return LiveRunOutput(results=[], duration_s=0.0)

    executor = ThreadPoolExecutor(max_workers=max_workers)
    try:
        for req in ordered:
            delay = req.arrival_s - now()
            if delay > 0:
                time.sleep(delay)
            with lock:
                depth = queue.depth
                decision = decide_with_load_awareness(
                    escalate_required=req.escalate_required,
                    risk=req.risk,
                    queue=queue,
                    target_depth=target_depth,
                )
                routed_to = "large" if decision.escalate else "small"
                if decision.escalate:
                    queue.enqueue()
                    depth_events.append((now(), queue.depth))
            executor.submit(worker, req, routed_to, decision.kind, depth)

        done.wait(timeout=drain_timeout_s)
    finally:
        # Don't block on stragglers past the drain timeout; their threads
        # finish on their own (each call has its own HTTP timeout).
        executor.shutdown(wait=False, cancel_futures=True)

    with lock:
        finished_results = sorted(results.values(), key=lambda r: r.slot)
        events = sorted(depth_events)
        duration = max((r.finished_s for r in finished_results), default=now())
        if remaining[0] > 0:
            duration = now()
    timed_out = sorted({r.slot for r in ordered} - {r.slot for r in finished_results})

    return LiveRunOutput(
        results=finished_results,
        duration_s=duration,
        large_depth_segments=_segments(events, duration),
        timed_out_slots=timed_out,
    )


def _segments(events: list[tuple[float, int]], end: float) -> list[tuple[float, float]]:
    """Turn (time, new_depth) change events into (depth, duration) pairs
    covering [0, end] -- the format simulation.engine's time-weighted
    helpers expect."""
    segments = []
    for (t, depth), (t_next, _) in zip(events, events[1:] + [(end, 0)]):
        dur = min(t_next, end) - t
        if dur > 0:
            segments.append((float(depth), dur))
    return segments
