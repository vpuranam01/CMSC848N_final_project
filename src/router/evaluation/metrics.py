"""Metrics for comparing routing policies, per the proposal's Baselines
and Metrics section: coding quality, group reliability, routing
efficiency, and system behavior (the last coming straight from
SimMetrics).
"""

from __future__ import annotations

from dataclasses import dataclass

from CMSC848N_final_project.src.router.evaluation.dataset import EvalItem
from CMSC848N_final_project.src.router.simulation.engine import SimMetrics, SimOutcome


@dataclass
class ComparisonMetrics:
    overall_pass_rate: float
    pass_rate_delta_vs_always_large: float | None

    small_retained_failure_rate: dict[str, float | None]
    """Per group, failure rate among items this policy kept on the SMALL
    model (not escalated). This -- and only this -- is the quantity
    `calibration.thresholds` controls to the target risk: the calibrated
    guarantee says nothing about items that got escalated, since the large
    model can fail too. `None` for a group with zero retained items under
    this policy (e.g. always_large retains nobody, anywhere)."""
    worst_group_small_retained_failure_rate: float | None
    n_groups_exceeding_budget: int | None
    """Counts only groups with a defined `small_retained_failure_rate`
    (i.e. ones this policy actually retained at least one item for)."""

    final_outcome_failure_rate: dict[str, float]
    """Per group, failure rate of the FINAL routed outcome (large model's
    result if escalated, small model's if not). This is the end-user-
    facing quality number, but it is NOT the quantity the threshold
    calibration bounds -- a group can have a low small_retained_failure_rate
    and still have a nonzero final_outcome_failure_rate purely because the
    large model also fails sometimes."""
    worst_group_final_failure_rate: float

    pct_to_large: float
    missed_escalations: int
    """Stayed on the small model but the small model would have failed."""
    unnecessary_escalations: int
    """Escalated to the large model but the small model would have passed anyway."""

    gpu_utilization: float
    throughput_per_s: float
    avg_queue_depth: float
    p95_queue_depth: float
    latency_p50_s: float
    latency_p95_s: float


def compute_metrics(
    outcomes: list[SimOutcome],
    sim_metrics: SimMetrics,
    items: list[EvalItem],
    item_order: list[int],
    groups: list[str],
    always_large_pass_rate: float | None = None,
    group_risk_budget: dict[str, float] | None = None,
) -> ComparisonMetrics:
    n = len(outcomes)
    overall_pass_rate = sum(o.passed for o in outcomes) / n if n else 0.0
    delta = overall_pass_rate - always_large_pass_rate if always_large_pass_rate is not None else None

    # Final-outcome failure rate: realized quality per group, mixing in
    # large-model failures for anything escalated.
    final_fail_count: dict[str, int] = {}
    final_total_count: dict[str, int] = {}
    # Small-retained failure rate: ONLY among items this policy kept on
    # the small model -- the quantity the calibrated threshold actually
    # bounds. Computed separately because they are not the same set.
    retained_fail_count: dict[str, int] = {}
    retained_total_count: dict[str, int] = {}
    missed = 0
    unnecessary = 0

    for o in outcomes:
        item = items[item_order[o.idx]]
        group = groups[item_order[o.idx]]
        final_total_count[group] = final_total_count.get(group, 0) + 1
        if not o.passed:
            final_fail_count[group] = final_fail_count.get(group, 0) + 1

        if not o.escalated:
            retained_total_count[group] = retained_total_count.get(group, 0) + 1
            if not item.small_passed:
                retained_fail_count[group] = retained_fail_count.get(group, 0) + 1
                missed += 1
        elif item.small_passed:
            unnecessary += 1

    final_outcome_failure_rate = {
        g: final_fail_count.get(g, 0) / final_total_count[g] for g in final_total_count
    }
    worst_group_final_failure_rate = (
        max(final_outcome_failure_rate.values()) if final_outcome_failure_rate else 0.0
    )

    small_retained_failure_rate: dict[str, float | None] = {
        g: (retained_fail_count.get(g, 0) / retained_total_count[g] if retained_total_count.get(g) else None)
        for g in final_total_count
    }
    defined_retained_rates = [r for r in small_retained_failure_rate.values() if r is not None]
    worst_group_small_retained_failure_rate = max(defined_retained_rates) if defined_retained_rates else None

    n_exceeding = None
    if group_risk_budget is not None:
        n_exceeding = sum(
            1
            for g, rate in small_retained_failure_rate.items()
            if rate is not None and g in group_risk_budget and rate > group_risk_budget[g]
        )

    return ComparisonMetrics(
        overall_pass_rate=overall_pass_rate,
        pass_rate_delta_vs_always_large=delta,
        small_retained_failure_rate=small_retained_failure_rate,
        worst_group_small_retained_failure_rate=worst_group_small_retained_failure_rate,
        n_groups_exceeding_budget=n_exceeding,
        final_outcome_failure_rate=final_outcome_failure_rate,
        worst_group_final_failure_rate=worst_group_final_failure_rate,
        pct_to_large=(sim_metrics.n_escalated / n) if n else 0.0,
        missed_escalations=missed,
        unnecessary_escalations=unnecessary,
        gpu_utilization=sim_metrics.gpu_utilization,
        throughput_per_s=sim_metrics.throughput_per_s,
        avg_queue_depth=sim_metrics.avg_queue_depth,
        p95_queue_depth=sim_metrics.p95_queue_depth,
        latency_p50_s=sim_metrics.latency_p50_s,
        latency_p95_s=sim_metrics.latency_p95_s,
    )
