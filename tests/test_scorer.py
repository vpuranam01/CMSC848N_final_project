from router.data.types import Problem
from router.execution.scorer import score_candidate

PROBLEM = Problem(
    task_id="synthetic/0",
    prompt="def add_one(x):\n    \"\"\"Add one to x.\"\"\"\n",
    canonical_solution="    return x + 1\n",
    test=(
        "def check(candidate):\n"
        "    assert candidate(1) == 2\n"
        "    assert candidate(-1) == 0\n"
    ),
    entry_point="add_one",
)

# Mirrors HumanEval/10 and /38: the prompt carries an import and a helper
# function that the candidate is expected to use but not redefine.
PROBLEM_WITH_PREAMBLE = Problem(
    task_id="synthetic/1",
    prompt=(
        "from typing import List\n\n\n"
        "def double(x: int) -> int:\n"
        "    return 2 * x\n\n\n"
        "def double_all(xs: List[int]) -> List[int]:\n"
        "    \"\"\"Double every element.\"\"\"\n"
    ),
    canonical_solution="    return [double(x) for x in xs]\n",
    test=(
        "def check(candidate):\n"
        "    assert candidate([1, 2]) == [2, 4]\n"
    ),
    entry_point="double_all",
)


def test_correct_candidate_passes():
    code = "def add_one(x):\n    return x + 1\n"
    result = score_candidate(code, PROBLEM)
    assert result.passed
    assert result.reason == "ok"


def test_incorrect_candidate_fails():
    code = "def add_one(x):\n    return x + 2\n"
    result = score_candidate(code, PROBLEM)
    assert not result.passed
    assert result.reason == "runtime error"


def test_candidate_relying_on_prompt_imports_and_helpers_passes():
    code = "def double_all(xs: List[int]) -> List[int]:\n    return [double(x) for x in xs]\n"
    result = score_candidate(code, PROBLEM_WITH_PREAMBLE)
    assert result.passed, result.sandbox.stderr


def test_body_only_candidate_completes_prompt_stub():
    result = score_candidate("    return x + 1\n", PROBLEM)
    assert result.passed, result.sandbox.stderr


def test_empty_candidate_fails_without_running():
    result = score_candidate("", PROBLEM)
    assert not result.passed
    assert result.reason == "empty candidate"


def test_infinite_loop_candidate_times_out():
    code = "def add_one(x):\n    while True:\n        pass\n"
    result = score_candidate(code, PROBLEM, timeout_s=1.0)
    assert not result.passed
    assert result.reason == "timeout"
