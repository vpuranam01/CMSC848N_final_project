"""MBPP loader, combined-benchmark loader and MBPP prompt/scoring, offline
(a small fixture in MBPP's jsonl format stands in for the real download)."""

import json

import pytest

from router.data.benchmarks import load_problems, parse_benchmark
from router.data.mbpp import load_mbpp
from router.execution.scorer import score_candidate
from router.generation import build_prompt

ROWS = [
    # few-shot prompt example: must be skipped
    {"task_id": 2, "text": "Few-shot example.", "code": "def f(x):\n    return x",
     "test_list": ["assert f(1) == 1"], "test_setup_code": "", "challenge_test_list": []},
    {"task_id": 11, "text": "Write a function to add two numbers.",
     "code": "def add(a, b):\n    return a + b",
     "test_list": ["assert add(1, 2) == 3", "assert add(0, 0) == 0", "assert add(-1, 1) == 0\n"],
     "test_setup_code": "", "challenge_test_list": []},
    # reference defines a helper first and the entry point is named `check`
    {"task_id": 56, "text": "Write a function to check a number.",
     "code": "def rev(n):\n    return int(str(n)[::-1])\ndef check(n):\n    return 2 * rev(n) == n + 1",
     "test_list": ["assert check(70) == False", "assert check(23) == False", "assert check(73) == True"],
     "test_setup_code": "", "challenge_test_list": []},
    # excluded as unsolvable (Node class only in the reference)
    {"task_id": 367, "text": "Tree problem.", "code": "class Node: pass\ndef g(r):\n    return 1",
     "test_list": ["assert g(root) == 1"], "test_setup_code": "root = Node()", "challenge_test_list": []},
]


@pytest.fixture
def cache(tmp_path):
    (tmp_path / "mbpp.jsonl").write_text("\n".join(json.dumps(r) for r in ROWS) + "\n")
    return tmp_path


def test_load_skips_few_shot_and_excluded(cache):
    problems = load_mbpp(cache_dir=cache)
    assert [p.task_id for p in problems] == ["Mbpp/11", "Mbpp/56"]


def test_entry_point_is_the_function_the_tests_call(cache):
    by_id = {p.task_id: p for p in load_mbpp(cache_dir=cache)}
    assert by_id["Mbpp/11"].entry_point == "add"
    assert by_id["Mbpp/56"].entry_point == "check"   # not the helper `rev`


def test_reference_solutions_pass_and_wrong_ones_fail(cache):
    for p in load_mbpp(cache_dir=cache):
        assert score_candidate(p.canonical_solution, p).passed, p.task_id
    add = load_mbpp(cache_dir=cache)[0]
    assert not score_candidate("def add(a, b):\n    return a - b", add).passed


def test_candidate_named_check_is_not_shadowed(cache):
    p = load_mbpp(cache_dir=cache)[1]
    wrong = "def check(n):\n    return True"
    assert not score_candidate(wrong, p).passed


def test_prompt_shows_task_and_tests(cache):
    p = load_mbpp(cache_dir=cache)[0]
    prompt = build_prompt(p)
    assert "Write a function to add two numbers." in prompt
    assert "assert add(1, 2) == 3" in prompt
    assert "Complete the following Python function" not in prompt   # HumanEval wording


def test_parse_benchmark():
    assert parse_benchmark("humaneval+mbpp") == ["humaneval", "mbpp"]
    assert parse_benchmark("MBPP") == ["mbpp"]
    assert parse_benchmark("apps") == ["apps"]
    for bad in ("", "codecontests", "mbpp+mbpp"):
        with pytest.raises(ValueError):
            parse_benchmark(bad)


def test_combined_limit_counts_total(cache, monkeypatch):
    import router.data.benchmarks as b
    from router.data.types import Problem

    fake_he = [Problem(f"HumanEval/{i}", "p", "s", "t", "f") for i in range(3)]
    monkeypatch.setitem(b._LOADERS, "humaneval", lambda cache_dir, limit, with_groups: fake_he[:limit])
    got = load_problems("humaneval+mbpp", cache_dir=cache, limit=4)
    assert [p.task_id for p in got] == ["HumanEval/0", "HumanEval/1", "HumanEval/2", "Mbpp/11"]
