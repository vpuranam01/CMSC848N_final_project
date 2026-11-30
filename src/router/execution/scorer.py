"""Combines a candidate implementation with a problem's test oracle and
runs it through the sandbox to get a pass/fail label.

Candidate code is expected to be a *complete* function definition (as
produced by `generation.prompting` + `generation.extraction`), not a bare
continuation of `problem.prompt` -- see prompting.py for why.
"""

from __future__ import annotations

from dataclasses import dataclass

from router.data.types import Problem
from router.execution.sandbox import SandboxResult, run_python_snippet


@dataclass
class ScoreResult:
    passed: bool
    sandbox: SandboxResult
    reason: str = ""
    """Short human-readable summary, e.g. "timeout" or "assertion failed"."""


def build_program(candidate_code: str, problem: Problem) -> str:
    return f"{candidate_code}\n\n{problem.test}\n\ncheck({problem.entry_point})\n"


def score_candidate(
    candidate_code: str, problem: Problem, timeout_s: float | None = None
) -> ScoreResult:
    if not candidate_code.strip():
        return ScoreResult(passed=False, sandbox=SandboxResult(None, "", "", False), reason="empty candidate")

    if timeout_s is None:
        timeout_s = problem.timeout_s
    program = build_program(candidate_code, problem)
    sandbox = run_python_snippet(program, timeout_s=timeout_s)

    if sandbox.timed_out:
        return ScoreResult(passed=False, sandbox=sandbox, reason="timeout")
    if sandbox.returncode == 0:
        return ScoreResult(passed=True, sandbox=sandbox, reason="ok")
    return ScoreResult(passed=False, sandbox=sandbox, reason="runtime error")
