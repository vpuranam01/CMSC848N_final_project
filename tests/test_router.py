from CMSC848N_final_project.src.router.classification.group_classifier import GroupClassifier
from CMSC848N_final_project.src.router.risk.risk_predictor import RiskPredictor
from CMSC848N_final_project.src.router.routing.router import RiskAwareRouter

TEXTS = [
    "dynamic programming longest increasing subsequence",
    "graph breadth first search shortest path",
] * 10
GROUPS = ["dynamic_programming", "graphs_trees"] * 10
# dp fails a lot, graphs rarely fails -- interleaved to match GROUPS'
# alternating dp/graphs/dp/graphs/... order.
_DP_FAILED = iter([True] * 8 + [False] * 2)
_GRAPH_FAILED = iter([False] * 8 + [True] * 2)
FAILED = [next(_DP_FAILED) if i % 2 == 0 else next(_GRAPH_FAILED) for i in range(20)]


def _build_router(thresholds):
    gclf = GroupClassifier().fit(TEXTS, GROUPS)
    risk_model = RiskPredictor().fit(TEXTS, GROUPS, FAILED)
    return RiskAwareRouter(gclf, risk_model, thresholds, default_threshold=0.5)


def test_ground_truth_group_bypasses_classifier():
    router = _build_router({"dynamic_programming": 0.9, "graphs_trees": 0.9})
    decision = router.decide("some ambiguous text", ground_truth_group="dynamic_programming")
    assert decision.group == "dynamic_programming"
    assert decision.group_source == "ground_truth"


def test_predicted_group_used_when_not_supplied():
    router = _build_router({"dynamic_programming": 0.9, "graphs_trees": 0.9})
    decision = router.decide("dynamic programming longest increasing subsequence")
    assert decision.group_source == "predicted"
    assert decision.group == "dynamic_programming"


def test_high_risk_group_escalates_with_strict_threshold():
    router = _build_router({"dynamic_programming": 0.2, "graphs_trees": 0.9})
    decision = router.decide(
        "dynamic programming longest increasing subsequence", ground_truth_group="dynamic_programming"
    )
    assert decision.escalate is True


def test_low_risk_group_does_not_escalate_with_loose_threshold():
    router = _build_router({"dynamic_programming": 0.95, "graphs_trees": 0.95})
    decision = router.decide(
        "graph breadth first search shortest path", ground_truth_group="graphs_trees"
    )
    assert decision.escalate is False


def test_unknown_group_falls_back_to_default_threshold():
    router = _build_router({"dynamic_programming": 0.9})  # no entry for graphs_trees
    decision = router.decide(
        "graph breadth first search shortest path", ground_truth_group="graphs_trees"
    )
    assert decision.threshold == 0.5


def test_decide_batch_matches_decide_one_by_one():
    router = _build_router({"dynamic_programming": 0.5, "graphs_trees": 0.5})
    texts = TEXTS[:4]
    batch = router.decide_batch(texts)
    singles = [router.decide(t) for t in texts]
    assert [d.group for d in batch] == [d.group for d in singles]
    assert [round(d.risk, 6) for d in batch] == [round(d.risk, 6) for d in singles]
