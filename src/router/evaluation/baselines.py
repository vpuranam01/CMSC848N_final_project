"""The six routing baselines compared in the proposal: always-small,
always-large, random, one global threshold, group-specific thresholds,
and group-specific thresholds plus load-aware escalation.

Each baseline reduces to two knobs on the shared simulation path
(simulation.engine.run_simulation): how `escalate_required` is computed
per request, and whether optional load-aware escalation is enabled at all
(`target_depth=0` means it never is -- a pure threshold policy with no
Step 4 slack).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from CMSC848N_final_project.src.router.evaluation.dataset import EvalItem
from CMSC848N_final_project.src.router.simulation.engine import SimMetrics, SimOutcome, SimRequest, run_simulation

RequiredFn = Callable[[list[float], list[str]], list[bool]]


@dataclass
class BaselineSpec:
    name: str
    target_depth: int
    """0 disables optional/load-aware escalation entirely (pure threshold policy)."""
    compute_required: RequiredFn


def _always_small(risks: list[float], groups: list[str]) -> list[bool]:
    return [False] * len(risks)


def _always_large(risks: list[float], groups: list[str]) -> list[bool]:
    return [True] * len(risks)


def _make_random(p: float, seed: int) -> RequiredFn:
    def fn(risks: list[float], groups: list[str]) -> list[bool]:
        rng = np.random.default_rng(seed)
        return [bool(x) for x in rng.random(len(risks)) < p]

    return fn


def _make_global_threshold(tau: float) -> RequiredFn:
    def fn(risks: list[float], groups: list[str]) -> list[bool]:
        return [r > tau for r in risks]

    return fn


def _make_group_threshold(thresholds: dict[str, float], default: float) -> RequiredFn:
    def fn(risks: list[float], groups: list[str]) -> list[bool]:
        return [r > thresholds.get(g, default) for r, g in zip(risks, groups, strict=True)]

    return fn


def build_baselines(
    global_tau: float,
    group_thresholds: dict[str, float],
    default_threshold: float = 0.5,
    random_p: float = 0.5,
    random_seed: int = 0,
    load_aware_target_depth: int = 4,
) -> dict[str, BaselineSpec]:
    return {
        "always_small": BaselineSpec("always_small", 0, _always_small),
        "always_large": BaselineSpec("always_large", 0, _always_large),
        "random": BaselineSpec("random", 0, _make_random(random_p, random_seed)),
        "global_threshold": BaselineSpec(
            "global_threshold", 0, _make_global_threshold(global_tau)
        ),
        "group_threshold": BaselineSpec(
            "group_threshold", 0, _make_group_threshold(group_thresholds, default_threshold)
        ),
        "group_threshold_load_aware": BaselineSpec(
            "group_threshold_load_aware",
            load_aware_target_depth,
            _make_group_threshold(group_thresholds, default_threshold),
        ),
    }


def align_to_arrivals(n_items: int, n_arrivals: int, seed: int = 0) -> list[int]:
    """Map each arrival slot to an item index. Samples with replacement
    when there are more simulated arrivals than distinct problems (a
    traffic-pattern run is usually much longer than the benchmark is
    wide); otherwise just uses items in order.
    """
    if n_arrivals <= n_items:
        return list(range(n_arrivals))
    rng = np.random.default_rng(seed)
    return [int(i) for i in rng.integers(0, n_items, size=n_arrivals)]


def run_baseline(
    spec: BaselineSpec,
    items: list[EvalItem],
    risks: list[float],
    groups: list[str],
    arrival_times: list[float],
    item_order: list[int],
    concurrency: int = 1,
) -> tuple[list[SimOutcome], SimMetrics]:
    """Build SimRequests for one baseline policy and run it through the engine.

    `item_order[i]` is the dataset index backing arrival slot `i` (see
    `align_to_arrivals`) -- the same mapping must be reused across
    baselines being compared so they see the identical request stream.
    """
    ordered_risks = [risks[i] for i in item_order]
    ordered_groups = [groups[i] for i in item_order]
    required = spec.compute_required(ordered_risks, ordered_groups)

    requests = [
        SimRequest(
            idx=slot,
            arrival_time=arrival_times[slot],
            risk=ordered_risks[slot],
            escalate_required=required[slot],
            small_latency_s=items[item_order[slot]].small_latency_s,
            large_latency_s=items[item_order[slot]].large_latency_s,
            small_passed=items[item_order[slot]].small_passed,
            large_passed=items[item_order[slot]].large_passed,
        )
        for slot in range(len(arrival_times))
    ]
    return run_simulation(requests, concurrency=concurrency, target_depth=spec.target_depth)
