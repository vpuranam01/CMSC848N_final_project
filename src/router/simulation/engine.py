"""Discrete-event simulation of the large model's GPU as a priority
multi-server queue (proposal Step 4 + System behavior metrics).

Each request already carries its router decision (required-escalate flag
and risk) and the actual small/large service times + pass/fail outcomes
recorded from a real (or mock) benchmark run -- the engine's only job is
to decide, event by event, when each admitted request actually starts and
finishes on the `concurrency`-server large-model GPU, respecting
priority: required escalations always start ahead of optional ones that
arrived earlier but haven't started service yet (non-preemptive -- an
optional request already *in service* is not interrupted).

IMPORTANT CAVEAT ON WHAT THIS MEASURES: every metric below (gpu_utilization,
throughput_per_s, queue depth, latency) is computed from a MODELED queue
over recorded per-request latencies -- it is not telemetry from a real GPU.
Concretely: (1) it uses `concurrency` as a simple server-slot count, not
real batching/scheduling behavior (a real vLLM server batches many
concurrent requests per GPU rather than running a fixed number of
independent "slots", so this is a coarse approximation of real throughput);
(2) the per-request latencies it replays were measured from SEQUENTIAL
generation calls (`run_baseline`'s one-request-at-a-time loop), not
latencies under real concurrent load, where GPU contention would change
them. Report these as "simulated GPU utilization" / "modeled latency",
never as measured hardware utilization, until this is validated against
an actual concurrent-serving deployment.
"""

from __future__ import annotations

import heapq
import itertools
import math
from dataclasses import dataclass

from CMSC848N_final_project.src.router.routing.load_aware import EscalationKind, QueueState, decide_with_load_awareness


@dataclass
class SimRequest:
    idx: int
    arrival_time: float
    risk: float
    escalate_required: bool
    small_latency_s: float
    large_latency_s: float
    small_passed: bool
    large_passed: bool


@dataclass
class SimOutcome:
    idx: int
    escalated: bool
    kind: EscalationKind
    wait_time_s: float
    """Queueing delay before service started (0 for small-model / immediate large-model starts)."""
    total_latency_s: float
    """arrival to final result, including any queueing delay."""
    passed: bool


@dataclass
class SimMetrics:
    n_requests: int
    n_required: int
    n_optional: int
    n_escalated: int
    gpu_utilization: float
    """Fraction of wall-clock duration the large-model GPU had >=1 request in service."""
    throughput_per_s: float
    """Escalated requests served per second of simulated duration."""
    avg_queue_depth: float
    p95_queue_depth: float
    latency_p50_s: float
    latency_p95_s: float


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    values = sorted(values)
    k = (len(values) - 1) * p
    f, c = math.floor(k), math.ceil(k)
    if f == c:
        return values[int(k)]
    return values[f] + (values[c] - values[f]) * (k - f)


def _time_weighted_avg(segments: list[tuple[float, float]]) -> float:
    """segments: (depth, duration) pairs. Average weighted by duration,
    not by number of segments -- see `_time_weighted_percentile` for why
    an unweighted average over event snapshots is wrong here."""
    total = sum(d for _, d in segments)
    if total <= 0:
        return 0.0
    return sum(depth * d for depth, d in segments) / total


def _time_weighted_percentile(segments: list[tuple[float, float]], p: float) -> float:
    """Percentile of `depth` weighted by how long the queue stayed there,
    not by how many (arbitrarily-spaced) event snapshots happened to land
    at that depth. A queue holding depth=1 continuously for 100s should
    report avg/p95 depth close to 1, not be diluted by the two instant
    snapshots (depth=1 at enqueue, depth=0 at dequeue) averaging to 0.5."""
    total = sum(d for _, d in segments)
    if total <= 0:
        return 0.0
    ordered = sorted(segments, key=lambda s: s[0])
    target = p * total
    cum = 0.0
    for depth, duration in ordered:
        cum += duration
        if cum >= target:
            return depth
    return ordered[-1][0]


_ARRIVAL, _DEPARTURE = 0, 1


def run_simulation(
    requests: list[SimRequest], concurrency: int = 1, target_depth: int = 4
) -> tuple[list[SimOutcome], SimMetrics]:
    if not requests:
        raise ValueError("run_simulation requires at least one request")

    seq = itertools.count()
    events: list[tuple[float, int, int, SimRequest]] = [
        (r.arrival_time, next(seq), _ARRIVAL, r) for r in requests
    ]
    heapq.heapify(events)

    queue_state = QueueState()
    busy = 0
    # waiting: heap of (priority_rank, secondary_key, seq, request).
    # priority_rank: required=0, optional=1 -- required always pops first.
    # secondary_key, within a rank: arrival_time for required (FCFS), but
    # -risk for optional, since the proposal prioritizes optional
    # escalations "according to their predicted failure risk" rather than
    # arrival order.
    waiting: list[tuple[int, float, int, SimRequest]] = []
    start_times: dict[int, float] = {}

    outcomes: list[SimOutcome] = []
    busy_time = 0.0
    sim_end = 0.0
    """Timestamp of the last processed event. Service can finish after the
    last arrival (tail latency), so this -- not the last arrival time --
    is the correct denominator for utilization/throughput: all events,
    including non-escalated arrivals, update it below."""
    queue_depth_segments: list[tuple[float, float]] = []  # (depth, duration held at that depth)
    last_depth_change_t = 0.0
    """Start of the current depth segment. Covers the FULL [0, sim_end]
    horizon, including the leading gap before the first escalation and the
    trailing gap after the last departure -- both held at depth 0. An
    earlier version only recorded segments between consecutive
    depth-changing events, so a trailing or leading idle gap (e.g. a
    non-escalated arrival processed after the queue had already drained)
    was silently excluded from the duration total, inflating avg/p95
    queue depth. Concretely: one request occupying the queue from t=10 to
    t=20, with nothing else until a non-escalated arrival at t=30, must
    report avg depth (1*10 + 0*20)/30 = 0.33 over the full 0-30s horizon,
    not 1*10/10 = 1.0 over just the recorded segment."""
    current_depth = 0

    def set_depth(t: float, new_depth: int) -> None:
        nonlocal busy_time, last_depth_change_t, current_depth
        duration = t - last_depth_change_t
        if duration > 0:
            queue_depth_segments.append((float(current_depth), duration))
            if current_depth > 0:
                busy_time += duration
        last_depth_change_t = t
        current_depth = new_depth

    def try_start_service(t: float) -> None:
        nonlocal busy
        while busy < concurrency and waiting:
            _, _, _, req = heapq.heappop(waiting)
            busy += 1
            start_times[req.idx] = t
            departure_time = t + req.large_latency_s
            heapq.heappush(events, (departure_time, next(seq), _DEPARTURE, req))

    while events:
        t, _, kind, req = heapq.heappop(events)
        sim_end = t

        if kind == _ARRIVAL:
            decision = decide_with_load_awareness(
                escalate_required=req.escalate_required,
                risk=req.risk,
                queue=queue_state,
                target_depth=target_depth,
            )
            if decision.escalate:
                queue_state.enqueue()
                priority_rank = 0 if decision.kind == EscalationKind.REQUIRED else 1
                secondary_key = req.arrival_time if priority_rank == 0 else -req.risk
                heapq.heappush(waiting, (priority_rank, secondary_key, next(seq), req))
                try_start_service(t)
                set_depth(t, busy + len(waiting))
            else:
                outcomes.append(
                    SimOutcome(
                        idx=req.idx,
                        escalated=False,
                        kind=EscalationKind.NONE,
                        wait_time_s=0.0,
                        total_latency_s=req.small_latency_s,
                        passed=req.small_passed,
                    )
                )
        else:  # _DEPARTURE
            busy -= 1
            queue_state.dequeue()
            start_time = start_times.pop(req.idx)
            wait = start_time - req.arrival_time
            outcomes.append(
                SimOutcome(
                    idx=req.idx,
                    escalated=True,
                    kind=EscalationKind.REQUIRED if req.escalate_required else EscalationKind.OPTIONAL,
                    wait_time_s=wait,
                    total_latency_s=t - req.arrival_time,
                    passed=req.large_passed,
                )
            )
            try_start_service(t)
            set_depth(t, busy + len(waiting))

    # Flush the final segment from the last depth change through sim_end --
    # without this, a trailing idle gap (e.g. a non-escalated arrival
    # processed after the queue had already drained) would be silently
    # excluded from the duration total used by avg/p95 queue depth below.
    set_depth(sim_end, current_depth)

    outcomes.sort(key=lambda o: o.idx)

    n_required = sum(1 for o in outcomes if o.kind == EscalationKind.REQUIRED)
    n_optional = sum(1 for o in outcomes if o.kind == EscalationKind.OPTIONAL)
    n_escalated = n_required + n_optional
    latencies = [o.total_latency_s for o in outcomes]

    metrics = SimMetrics(
        n_requests=len(outcomes),
        n_required=n_required,
        n_optional=n_optional,
        n_escalated=n_escalated,
        gpu_utilization=(busy_time / sim_end) if sim_end > 0 else 0.0,
        throughput_per_s=(n_escalated / sim_end) if sim_end > 0 else 0.0,
        avg_queue_depth=_time_weighted_avg(queue_depth_segments),
        p95_queue_depth=_time_weighted_percentile(queue_depth_segments, 0.95),
        latency_p50_s=_percentile(latencies, 0.50),
        latency_p95_s=_percentile(latencies, 0.95),
    )
    return outcomes, metrics
