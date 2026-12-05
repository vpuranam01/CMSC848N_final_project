"""Combines a candidate implementation with a problem's test oracle and
runs it through the sandbox to get a pass/fail label.

Candidate code is expected to be a *complete* function definition (as
produced by `generation.prompting` + `generation.extraction`). The
problem's own prompt is placed in front of it because HumanEval prompts
carry imports (e.g. `from typing import List`) and, for a few problems
(HumanEval/10, 32, 38, 50), helper functions the solution calls. The
prompt's docstring-only stub of the entry point is then redefined by the
candidate's full definition.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

from router.data.types import Problem
from router.execution.sandbox import SandboxResult, run_python_snippet
from router.execution.stdio import run_io_tests


@dataclass
class ScoreResult:
    passed: bool
    sandbox: SandboxResult
    reason: str = ""
    """Short human-readable summary, e.g. "timeout" or "assertion failed"."""


def build_program(candidate_code: str, problem: Problem) -> str:
    # MBPP prompts are plain English (task + asserts), not Python, so they
    # can't go in front of the code; HumanEval and MBPP+ prompts are Python.
    prefix = "" if problem.benchmark == "mbpp" else f"{problem.prompt}\n"
    return (
        f"{prefix}"
        f"{candidate_code}\n\n"
        f"{problem.test}\n\n"
        f"check({problem.entry_point})\n"
    )


def score_candidate(
    candidate_code: str, problem: Problem, timeout_s: float | None = None
) -> ScoreResult:
    """`timeout_s` defaults to the problem's own limit (`problem.timeout_s`)."""
    if timeout_s is None:
        timeout_s = problem.timeout_s
    if not candidate_code.strip():
        return ScoreResult(passed=False, sandbox=SandboxResult(None, "", "", False), reason="empty candidate")

    if problem.benchmark == "apps":
        # stdin/stdout program: run it once per hidden test; problem.timeout_s
        # is the per-test limit here (execution.stdio).
        tests = json.loads(problem.test)
        res = run_io_tests(candidate_code, tests["inputs"], tests["outputs"], timeout_s=timeout_s)
        sandbox = res.sandbox or SandboxResult(None, "", "", False)
        return ScoreResult(passed=res.passed, sandbox=sandbox, reason=res.reason)

    program = build_program(candidate_code, problem)
    sandbox = run_python_snippet(program, timeout_s=timeout_s)

    if sandbox.timed_out:
        return ScoreResult(passed=False, sandbox=sandbox, reason="timeout")
    if sandbox.returncode == 0:
        return ScoreResult(passed=True, sandbox=sandbox, reason="ok")
    return ScoreResult(passed=False, sandbox=sandbox, reason="runtime error")
