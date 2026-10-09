"""Per-group and global risk thresholds (proposal Step 3), chosen with an
empirical threshold-selection rule INSPIRED BY Conformal Risk Control's
finite-sample correction -- not a proven CRC guarantee. Flagging this
explicitly: standard CRC (Angelopoulos et al., arxiv.org/abs/2208.02814)
proves its risk bound for a MONOTONE loss as a function of the threshold.
Our loss -- failure rate among calibration points currently kept on the
small model -- is not obviously monotone in tau: as tau increases, both
the composition of the "kept" set and the risk model's own calibration
quality can change in ways that aren't guaranteed to move risk in one
direction. We rely on the risk predictor being reasonably well-ranked
(which should hold if it has real signal, and should be checked via its
AUC before trusting these thresholds -- see RiskPredictor.evaluate), but
we have not proven the formal bound holds here. Treat `achieved_risk`
below as a useful finite-sample-corrected empirical estimate, not a
certified guarantee, until that's established.

Routing rule: escalate to the large model if predicted risk > tau_g,
otherwise stay on the small model. We want the LARGEST tau_g (fewest
escalations) such that the corrected empirical failure rate among
calibration points kept on the small model (risk <= tau_g) is still
<= target_risk. IMPORTANT: this failure rate is computed ONLY over items
kept on the small model -- it says nothing about the failure rate of
items that get escalated (the large model can fail too). Don't conflate
this calibrated quantity with a group's overall/final failure rate; see
`evaluation.metrics.ComparisonMetrics` for both, kept as separate fields
for exactly this reason.

The "+1/(k+1)" correction (rather than the raw empirical rate) is the
standard CRC finite-sample adjustment: even granting the monotonicity
assumption above, it is what makes the bound hold over calibration-set
draws rather than just on this particular sample, at the cost of being
conservative when k is small. One consequence worth knowing: for small
target_risk and small k, no threshold may satisfy the bound at all (even
keeping zero points on the small model gives "risk" 1/(k+1) > target when
k is small) -- in that case we correctly return -inf, i.e. "escalate
everything in this group", rather than a falsely confident threshold.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class ThresholdResult:
    group: str
    threshold: float
    """Escalate if risk > threshold. -inf means "escalate everything"
    (not enough calibration evidence to certify any risk level is safe)."""
    n_calib: int
    achieved_risk: float | None
    """Corrected empirical failure rate among calibration points kept on
    the small model at this threshold. None if n_calib == 0."""
    fallback_to_global: bool = False
    """True if this group had too little calibration data and inherited
    the pooled global threshold instead of its own."""


def _search_threshold(
    risks: list[float], failed: list[bool], target_risk: float
) -> tuple[float, float | None]:
    """Find tau maximizing kept-small coverage subject to the corrected
    risk bound, evaluated over whole tie groups.

    The routing rule at deployment is "keep small if risk <= tau", which
    means a candidate tau must be validated against ALL calibration points
    sharing that exact risk value, not just a positionally-selected subset
    of them. Checking individual array positions one at a time (as an
    earlier version of this function did) silently under-counts tied
    points: e.g. risks=[0.1,0.1,0.1], failed=[False,True,True],
    target=0.5 -- checking position 0 alone reports achievable risk 0.5
    and picks tau=0.1, but the deployed rule "risk<=0.1" actually retains
    all three points (true corrected risk 0.75), since there is no way to
    keep only one of three identically-scored points. Grouping by unique
    risk value below fixes this: a tie group is included or excluded as a
    whole.
    """
    if not risks:
        return -math.inf, None

    pairs = sorted(zip(risks, failed, strict=True), key=lambda p: p[0])
    best_tau = -math.inf
    best_risk: float | None = None
    cum_fail = 0
    k = 0
    i = 0
    n = len(pairs)
    while i < n:
        tau_candidate = pairs[i][0]
        # Advance through the whole tie group at this risk value together.
        j = i
        while j < n and pairs[j][0] == tau_candidate:
            cum_fail += int(pairs[j][1])
            j += 1
        k += j - i
        i = j

        corrected = (cum_fail + 1) / (k + 1)
        if corrected <= target_risk:
            best_tau = tau_candidate
            best_risk = corrected
    return best_tau, best_risk


def broadcast_threshold(tau: float, groups: list[str]) -> dict[str, float]:
    """Turn one global threshold into a `{group: tau}` dict with the same
    shape as `calibrate_group_thresholds` output, so the router doesn't
    need to know whether it's running the global-threshold baseline or
    the group-specific one.
    """
    return dict.fromkeys(groups, tau)


def calibrate_global_threshold(
    risks: list[float], failed: list[bool], target_risk: float
) -> ThresholdResult:
    tau, achieved = _search_threshold(risks, failed, target_risk)
    return ThresholdResult(
        group="__global__", threshold=tau, n_calib=len(risks), achieved_risk=achieved
    )


def calibrate_group_thresholds(
    group_risks: dict[str, list[float]],
    group_failed: dict[str, list[bool]],
    target_risk: float | dict[str, float],
    min_calib_size: int = 20,
) -> dict[str, ThresholdResult]:
    """One threshold per group, falling back to the pooled global
    threshold for any group with fewer than `min_calib_size` calibration
    examples (too little data to calibrate reliably on its own).
    """
    all_risks = [r for rs in group_risks.values() for r in rs]
    all_failed = [f for fs in group_failed.values() for f in fs]
    global_target = target_risk if isinstance(target_risk, float) else max(target_risk.values())
    global_result = calibrate_global_threshold(all_risks, all_failed, global_target)

    results: dict[str, ThresholdResult] = {}
    for group, risks in group_risks.items():
        failed = group_failed[group]
        target = target_risk if isinstance(target_risk, float) else target_risk[group]

        if len(risks) < min_calib_size:
            results[group] = ThresholdResult(
                group=group,
                threshold=global_result.threshold,
                n_calib=len(risks),
                achieved_risk=global_result.achieved_risk,
                fallback_to_global=True,
            )
            continue

        tau, achieved = _search_threshold(risks, failed, target)
        results[group] = ThresholdResult(
            group=group, threshold=tau, n_calib=len(risks), achieved_risk=achieved
        )
    return results
