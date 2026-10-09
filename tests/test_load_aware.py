from CMSC848N_final_project.src.router.routing.load_aware import (
    EscalationKind,
    QueueState,
    decide_with_load_awareness,
    rank_optional_candidates,
)


def test_required_escalation_always_wins_regardless_of_queue():
    queue = QueueState()
    queue.depth = 999  # far over any target
    decision = decide_with_load_awareness(escalate_required=True, risk=0.9, queue=queue, target_depth=2)
    assert decision.escalate is True
    assert decision.kind == EscalationKind.REQUIRED


def test_optional_escalation_allowed_when_queue_below_target():
    queue = QueueState()
    queue.depth = 1
    decision = decide_with_load_awareness(escalate_required=False, risk=0.3, queue=queue, target_depth=2)
    assert decision.escalate is True
    assert decision.kind == EscalationKind.OPTIONAL


def test_optional_escalation_blocked_when_queue_at_or_above_target():
    queue = QueueState()
    queue.depth = 2
    decision = decide_with_load_awareness(escalate_required=False, risk=0.3, queue=queue, target_depth=2)
    assert decision.escalate is False
    assert decision.kind == EscalationKind.NONE


def test_queue_state_enqueue_dequeue():
    queue = QueueState()
    queue.enqueue()
    queue.enqueue()
    assert queue.depth == 2
    queue.dequeue()
    assert queue.depth == 1
    queue.dequeue()
    queue.dequeue()  # should clamp at 0, not go negative
    assert queue.depth == 0


def test_rank_optional_candidates_orders_by_descending_risk():
    risks = [0.1, 0.9, 0.5, 0.3]
    indices = [0, 1, 2, 3]
    ranked = rank_optional_candidates(risks, indices)
    assert ranked == [1, 2, 3, 0]
