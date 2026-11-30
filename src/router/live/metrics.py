"""Convert a live run into the simulator's outcome/metrics types so
`evaluation.metrics.compute_metrics` scores live and simulated runs the
same way (same pass-rate, per-group failure, missed/unnecessary escalation
definitions).

What the system-behavior fields mean for a LIVE run:

* `gpu_utilization`: fraction of the run during which the client had >= 1
  request in flight to the large server ("large server busy", observed
  client-side) -- the same definition the simulator uses. The *measured*
  hardware utilization from nvidia-smi is reported separately
  (`telemetry.GpuSampler`), since a busy vLLM server rarely runs a GPU at
  100%.
* `avg_queue_depth` / `p95_queue_depth`: time-weighted in-flight count to
  the large server (requests sent and not yet answered, i.e. vLLM running
  + waiting from this client's point of view).
* `latency_*`: scheduled arrival -> response received, real wall clock.
* `SimOutcome.wait_time_s`: client-side dispatch lag only; time spent
  queued inside vLLM is not visible per request (see VllmQueueSampler for
  the server-side aggregate).
"""

from __future__ import annotations

from router.live.runner import LiveRunOutput
from router.routing.load_aware import EscalationKind
from router.simulation.engine import (
    SimMetrics,
    SimOutcome,
    _percentile,
    _time_weighted_avg,
    _time_weighted_percentile,
)


def live_to_sim(output: LiveRunOutput) -> tuple[list[SimOutcome], SimMetrics]:
    """Requires every result to have been scored (`passed` set)."""
    outcomes = []
    for r in output.results:
        if r.passed is None:
            raise ValueError(f"slot {r.slot} has not been scored yet")
        outcomes.append(
            SimOutcome(
                idx=r.slot,
                escalated=r.routed_to == "large",
                kind=r.kind,
                wait_time_s=max(0.0, r.dispatch_lag_s),
                total_latency_s=r.total_latency_s,
                passed=r.passed,
            )
        )

    n_required = sum(1 for o in outcomes if o.kind == EscalationKind.REQUIRED)
    n_optional = sum(1 for o in outcomes if o.kind == EscalationKind.OPTIONAL)
    n_escalated = n_required + n_optional
    segs = output.large_depth_segments
    total = sum(d for _, d in segs)
    busy = sum(d for depth, d in segs if depth > 0)
    latencies = [o.total_latency_s for o in outcomes]
    duration = output.duration_s

    metrics = SimMetrics(
        n_requests=len(outcomes),
        n_required=n_required,
        n_optional=n_optional,
        n_escalated=n_escalated,
        gpu_utilization=(busy / total) if total > 0 else 0.0,
        throughput_per_s=(n_escalated / duration) if duration > 0 else 0.0,
        avg_queue_depth=_time_weighted_avg(segs),
        p95_queue_depth=_time_weighted_percentile(segs, 0.95),
        latency_p50_s=_percentile(latencies, 0.50),
        latency_p95_s=_percentile(latencies, 0.95),
    )
    return outcomes, metrics
