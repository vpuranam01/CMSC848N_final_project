"""Combines the group classifier, risk predictor, and calibrated
thresholds into one routing decision per request (proposal Steps 1-3).

Load-aware slack (Step 4) is layered on top of this in
`routing.load_aware` -- this module only produces the *required*
escalation decision (risk above the group's threshold), not the final
small/large assignment once GPU queue state is considered.
"""

from __future__ import annotations

from dataclasses import dataclass

from CMSC848N_final_project.src.router.classification.group_classifier import GroupClassifier
from CMSC848N_final_project.src.router.risk.risk_predictor import RiskPredictor


@dataclass
class RoutingDecision:
    group: str
    group_source: str
    """"ground_truth" if a benchmark tag/group was supplied, else "predicted"."""
    risk: float
    threshold: float
    escalate: bool
    """Required escalation: risk > threshold for this group."""


class RiskAwareRouter:
    def __init__(
        self,
        group_classifier: GroupClassifier,
        risk_predictor: RiskPredictor,
        thresholds: dict[str, float],
        default_threshold: float = 0.5,
    ):
        self.group_classifier = group_classifier
        self.risk_predictor = risk_predictor
        self.thresholds = thresholds
        self.default_threshold = default_threshold
        """Used for any group with no calibrated threshold (e.g. one the
        classifier predicts but calibration never saw)."""

    def decide(self, text: str, ground_truth_group: str | None = None) -> RoutingDecision:
        return self.decide_batch([text], [ground_truth_group])[0]

    def decide_batch(
        self, texts: list[str], ground_truth_groups: list[str | None] | None = None
    ) -> list[RoutingDecision]:
        n = len(texts)
        if ground_truth_groups is None:
            ground_truth_groups = [None] * n

        groups: list[str | None] = list(ground_truth_groups)
        sources = ["ground_truth" if g is not None else "predicted" for g in ground_truth_groups]

        need_predict_idx = [i for i, g in enumerate(groups) if g is None]
        if need_predict_idx:
            preds = self.group_classifier.predict([texts[i] for i in need_predict_idx])
            for idx, pred in zip(need_predict_idx, preds, strict=True):
                groups[idx] = pred

        risks = self.risk_predictor.predict_proba(texts, groups)  # type: ignore[arg-type]

        decisions = []
        for group, source, risk in zip(groups, sources, risks, strict=True):
            tau = self.thresholds.get(group, self.default_threshold)
            decisions.append(
                RoutingDecision(
                    group=group,
                    group_source=source,
                    risk=float(risk),
                    threshold=tau,
                    escalate=bool(risk > tau),
                )
            )
        return decisions
