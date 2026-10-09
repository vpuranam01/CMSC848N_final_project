"""Load-aware slack (proposal Step 4): turns a router's *required*
escalation decision into a *final* small/large assignment by also
considering the large model's current queue depth.

Required escalations (risk > group threshold) always go to the large
model and get priority. Requests below threshold are only sent as
*optional* escalations if the large-model queue is currently below a
target depth q* -- and among optional candidates, higher-risk ones are
served first (closest to the threshold, i.e. most likely to be worth it).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class EscalationKind(Enum):
    NONE = "none"
    """Stayed on the small model."""
    REQUIRED = "required"
    """risk > threshold -- always escalated."""
    OPTIONAL = "optional"
    """risk <= threshold but escalated anyway because the large model had spare capacity."""


@dataclass
class LoadAwareDecision:
    escalate: bool
    kind: EscalationKind


class QueueState:
    """Tracks the large model's queue depth as the load-aware policy
    admits/releases requests. A thin wrapper so the policy and the
    simulation engine (routing.load_aware vs simulation.engine) agree on
    one definition of "queue depth" without the policy needing to know
    about arrival/service times.
    """

    def __init__(self) -> None:
        self.depth = 0

    def enqueue(self) -> None:
        self.depth += 1

    def dequeue(self) -> None:
        self.depth = max(0, self.depth - 1)


def decide_with_load_awareness(
    escalate_required: bool, risk: float, queue: QueueState, target_depth: int
) -> LoadAwareDecision:
    """Apply the queue-based optional-escalation rule to one request's
    required-escalation decision.

    `risk` is accepted (and documented) for callers that want to batch-sort
    optional candidates by risk before calling this -- see
    `rank_optional_candidates` -- but a single-request decision only needs
    the required flag and current queue depth.
    """
    if escalate_required:
        return LoadAwareDecision(escalate=True, kind=EscalationKind.REQUIRED)
    if queue.depth < target_depth:
        return LoadAwareDecision(escalate=True, kind=EscalationKind.OPTIONAL)
    return LoadAwareDecision(escalate=False, kind=EscalationKind.NONE)


def rank_optional_candidates(risks: list[float], indices: list[int]) -> list[int]:
    """Order optional-escalation candidates (below their threshold, so not
    required) by descending risk -- the proposal says optional requests
    "will be prioritized according to their predicted failure risk".
    """
    return sorted(indices, key=lambda i: risks[i], reverse=True)
