"""Shared problem representation, independent of which benchmark it came from."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Problem:
    """One coding problem with an executable test oracle.

    `tags` holds benchmark-provided topic labels (e.g. LiveCodeBench tags)
    used later to train/evaluate the task-group classifier (proposal Step 1).
    Vanilla HumanEval has no tags, so this defaults to empty.
    """

    task_id: str
    prompt: str
    """Function signature + docstring, given to the model as context."""
    canonical_solution: str
    test: str
    """Test code; combined with the candidate implementation at scoring time."""
    entry_point: str
    """Name of the function the candidate implementation must define."""
    tags: list[str] = field(default_factory=list)
    benchmark: str = "humaneval"
    """Which benchmark this came from; selects the generation prompt template."""
    timeout_s: float = 10.0
    """Time limit for running the problem's whole test oracle once."""
