"""Qualitative failure inspection, as distinct from the aggregate counts
in ComparisonMetrics -- the proposal's "Preliminary evidence" work needs
actual examples of what went wrong, not just a missed_escalations count.

Three failure modes are worth looking at separately, not two -- an earlier
version of this module conflated the second and third below into one
"double failure" bucket, which hid a meaningfully different and more
actionable case:

- Missed escalations: stayed on the small model, which failed. These are
  errors the router is directly responsible for -- a better risk predictor
  or lower threshold would have caught them.
- Double failures: escalated to the large model, which ALSO failed, AND
  the small model would have failed too. Not the router's fault in the
  same sense -- no routing policy fixes these, since even "always_large"
  gets them wrong. Tells you the large model's own residual error rate.
- Harmful escalations: escalated to the large model, which failed, but the
  SMALL model would have passed. This is actively worse than doing
  nothing: the router discarded a working answer and got a wrong one
  instead. Unlike "unnecessary" escalations in ComparisonMetrics (which
  just means wasted GPU time), this is a correctness regression, and it's
  worth knowing whether it's rare or common separately from the harmless
  "unnecessary but still correct" case.
"""

from __future__ import annotations

from dataclasses import dataclass

from CMSC848N_final_project.src.router.evaluation.dataset import EvalItem
from CMSC848N_final_project.src.router.simulation.engine import SimOutcome


@dataclass
class FailureExample:
    task_id: str
    group: str
    risk: float
    escalated: bool


def find_failure_examples(
    outcomes: list[SimOutcome],
    items: list[EvalItem],
    item_order: list[int],
    groups: list[str],
    risks: list[float],
    max_examples: int = 10,
) -> dict[str, list[FailureExample]]:
    missed: dict[str, FailureExample] = {}
    double_failures: dict[str, FailureExample] = {}
    harmful_escalations: dict[str, FailureExample] = {}

    for o in outcomes:
        item = items[item_order[o.idx]]
        group = groups[item_order[o.idx]]
        risk = risks[item_order[o.idx]]

        # Traffic simulation samples the same underlying problem into many
        # arrival slots (far more simulated requests than distinct
        # problems), so dedupe by task_id -- a problem failing 50 times
        # because it was *sampled* 50 times isn't 50 distinct pieces of
        # evidence, it's the same one.
        if not o.escalated and not item.small_passed:
            missed[item.task_id] = FailureExample(item.task_id, group, risk, escalated=False)
        elif o.escalated and not item.large_passed:
            example = FailureExample(item.task_id, group, risk, escalated=True)
            if item.small_passed:
                harmful_escalations[item.task_id] = example
            else:
                double_failures[item.task_id] = example

    def _ranked(bucket: dict[str, FailureExample]) -> list[FailureExample]:
        return sorted(bucket.values(), key=lambda e: e.risk, reverse=True)[:max_examples]

    return {
        "missed_escalations": _ranked(missed),
        "double_failures": _ranked(double_failures),
        "harmful_escalations": _ranked(harmful_escalations),
    }
