"""Soft pass@1 labels from several samples per (problem, model).

A single generation per problem gives a noisy binary label: in the first
HumanEval runs, 28 of 164x2 labels flipped between two runs, and 10 of the
41 "large-only" problems were large-only in one run but not the other. With
n samples per problem at the deployment temperature, the pass rate k/n
estimates the probability that ONE call (what the router actually makes)
passes -- the soft pass@1 label.

`outcome` buckets each problem by both models' pass rates, using the
thresholds in `Thresholds`:
  large_only  small rarely passes, large usually does  -> routing matters
  small_only  the reverse (escalating would hurt)
  both_pass   both usually pass                        -> keep on small
  both_fail   both rarely pass                         -> nothing helps
  uncertain   anything in between (a model is ~coin-flip on it)
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass

from router.storage.records import RunRecord


@dataclass(frozen=True)
class Thresholds:
    low: float = 0.2
    """A model 'rarely passes' a problem if its pass rate is <= low."""
    high: float = 0.8
    """A model 'usually passes' a problem if its pass rate is >= high."""


@dataclass
class ModelStats:
    n: int
    """Samples with a real outcome (model-call failures excluded)."""
    k: int
    """How many of those passed."""
    n_call_errors: int = 0

    @property
    def pass_rate(self) -> float:
        return self.k / self.n if self.n else float("nan")


@dataclass
class SoftLabel:
    task_id: str
    small: ModelStats
    large: ModelStats
    outcome: str


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a pass rate -- with n=10 a rate of 0.3
    is really 'somewhere in 0.11-0.60', worth showing next to the point value."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def classify(small_rate: float, large_rate: float, t: Thresholds = Thresholds()) -> str:
    small_low, small_high = small_rate <= t.low, small_rate >= t.high
    large_low, large_high = large_rate <= t.low, large_rate >= t.high
    if small_low and large_high:
        return "large_only"
    if small_high and large_low:
        return "small_only"
    if small_high and large_high:
        return "both_pass"
    if small_low and large_low:
        return "both_fail"
    return "uncertain"


def _sample_key(r: RunRecord, fallback: int) -> int:
    idx = r.extra.get("sample_idx") if isinstance(r.extra, dict) else None
    return int(idx) if idx is not None else fallback


def model_stats(records: list[RunRecord]) -> ModelStats:
    """Stats over one (task, model)'s records. If a sample_idx appears more
    than once (a failed call that was retried on resume), the last real
    outcome for that index wins."""
    by_idx: dict[int, RunRecord] = {}
    n_errors = 0
    for pos, r in enumerate(records):
        if r.call_error:
            n_errors += 1
            continue
        by_idx[_sample_key(r, fallback=-1 - pos)] = r
    k = sum(1 for r in by_idx.values() if r.passed)
    return ModelStats(n=len(by_idx), k=k, n_call_errors=n_errors)


def compute_soft_labels(
    records: list[RunRecord],
    thresholds: Thresholds = Thresholds(),
    small_name: str = "small",
    large_name: str = "large",
) -> list[SoftLabel]:
    grouped: dict[str, dict[str, list[RunRecord]]] = defaultdict(lambda: defaultdict(list))
    for r in records:
        grouped[r.task_id][r.model_name].append(r)

    labels = []
    for task_id, per_model in grouped.items():
        if small_name not in per_model or large_name not in per_model:
            continue
        small = model_stats(per_model[small_name])
        large = model_stats(per_model[large_name])
        if small.n == 0 or large.n == 0:
            continue
        labels.append(SoftLabel(task_id, small, large, classify(small.pass_rate, large.pass_rate, thresholds)))
    return labels
