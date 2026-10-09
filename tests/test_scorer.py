from CMSC848N_final_project.src.router.data.types import Problem
from CMSC848N_final_project.src.router.execution.scorer import score_candidate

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


def test_empty_candidate_fails_without_running():
    result = score_candidate("", PROBLEM)
    assert not result.passed
    assert result.reason == "empty candidate"


def test_infinite_loop_candidate_times_out():
    code = "def add_one(x):\n    while True:\n        pass\n"
    result = score_candidate(code, PROBLEM, timeout_s=1.0)
    assert not result.passed
    assert result.reason == "timeout"
