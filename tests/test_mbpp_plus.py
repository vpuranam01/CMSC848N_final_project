"""MBPP+ loader and test oracle (router.data.mbpp_plus), on small synthetic
rows in the MbppPlus.jsonl format so the tests don't need the real file."""

import json

import pytest

from router.data.mbpp_plus import load_mbpp_plus, reference_with_contract
from router.data.mbpp_plus_inputs import deserialize_inputs
from router.evaluation.example_check import validate_examples
from router.execution import score_candidate
from router.generation import build_prompt

ROWS = [
    {  # task 2: inputs are tuples stored as JSON lists
        "task_id": "Mbpp/2",
        "prompt": '"""\nWrite a function to find the shared elements.\n'
                  'assert set(similar_elements((3, 4, 5, 6),(5, 7, 4, 10))) == set((4, 5))\n"""\n',
        "entry_point": "similar_elements",
        "canonical_solution": "\ndef similar_elements(a, b):\n  return tuple(set(a) & set(b))\n",
        "base_input": [[[3, 4, 5, 6], [5, 7, 4, 10]]],
        "plus_input": [[[1, 2], [2, 3]], [[], [1]]],
        "atol": 0,
        "contract": '\n  assert isinstance(a, tuple), "invalid inputs" # $_CONTRACT_$\n'
                    '  assert isinstance(b, tuple), "invalid inputs" # $_CONTRACT_$\n',
        "assertion": "",
    },
    {  # the function itself is named `check`; one plus input violates the contract
        "task_id": "Mbpp/56",
        "prompt": '"""\nWrite a function that doubles n.\nassert check(2) == 4\n"""\n',
        "entry_point": "check",
        "canonical_solution": "\ndef check(n):\n    return 2 * n\n",
        "base_input": [[2], [5]],
        "plus_input": [[-1]],
        "atol": 0,
        "contract": '\n    assert n >= 0, "invalid inputs" # $_CONTRACT_$\n',
        "assertion": "",
    },
    {  # regex task returning re.Match objects
        "task_id": "Mbpp/787",
        "prompt": '"""\nMatch an a followed by bs.\nassert not text_match_three("ac")\n"""\n',
        "entry_point": "text_match_three",
        "canonical_solution": "\nimport re\ndef text_match_three(text):\n    return re.search('ab+', text)\n",
        "base_input": [["ac"], ["abbb"]],
        "plus_input": [],
        "atol": 0,
        "contract": "",
        "assertion": "",
    },
]


@pytest.fixture
def problems(tmp_path):
    (tmp_path / "MbppPlus.jsonl").write_text("\n".join(json.dumps(r) for r in ROWS), encoding="utf-8")
    return {p.task_id: p for p in load_mbpp_plus(cache_dir=tmp_path)}


def test_reference_passes_its_own_tests(problems):
    for p in problems.values():
        assert score_candidate(p.canonical_solution, p).passed, p.task_id


def test_wrong_answer_fails(problems):
    p = problems["Mbpp/2"]
    assert not score_candidate("def similar_elements(a, b):\n    return ()\n", p).passed


def test_inputs_are_converted_to_tuples():
    assert deserialize_inputs(2, [[[1, 2], [3]]]) == [[(1, 2), (3,)]]
    assert deserialize_inputs(999, [[[1, 2]]]) == [[[1, 2]]]  # untouched


def test_answer_that_needs_tuples_passes(problems):
    # Tuple concatenation would crash if inputs were still lists.
    code = "def similar_elements(a, b):\n    return tuple(x for x in a + () if x in b)\n"
    assert score_candidate(code, problems["Mbpp/2"]).passed


def test_set_equality_tasks_ignore_order_and_container(problems):
    # similar_elements is one of EvalPlus's set-equality tasks.
    p = problems["Mbpp/2"]
    assert score_candidate("def similar_elements(a, b):\n    return set(a) & set(b)\n", p).passed
    assert score_candidate("def similar_elements(a, b):\n    return sorted(set(a) & set(b), reverse=True)\n", p).passed
    assert not score_candidate("def similar_elements(a, b):\n    return set(a) | set(b)\n", p).passed


def test_function_named_check_is_not_shadowed(problems):
    p = problems["Mbpp/56"]
    assert score_candidate("def check(n):\n    return n + n\n", p).passed
    assert not score_candidate("def check(n):\n    return n * n\n", p).passed


def test_contract_violating_inputs_are_skipped(problems):
    # n = -1 violates the contract, so an answer that rejects it still passes.
    code = "def check(n):\n    if n < 0:\n        raise ValueError\n    return 2 * n\n"
    assert score_candidate(code, problems["Mbpp/56"]).passed


def test_regex_match_objects_compare_by_whether_they_matched(problems):
    p = problems["Mbpp/787"]
    assert score_candidate("import re\ndef text_match_three(t):\n    return re.search('ab+', t)\n", p).passed
    assert score_candidate("import re\ndef text_match_three(t):\n    return bool(re.search('ab+', t))\n", p).passed
    assert not score_candidate("def text_match_three(t):\n    return True\n", p).passed


def test_contract_is_inserted_after_the_def_line():
    src = reference_with_contract(ROWS[0])
    lines = src.strip().splitlines()
    assert lines[0].startswith("def similar_elements")
    assert "isinstance(a, tuple)" in lines[1]


def test_visible_example_is_found_and_prompt_names_the_function(problems):
    p = problems["Mbpp/2"]
    ex = validate_examples(p)
    assert [e.expr for e in ex] == ["set(similar_elements((3, 4, 5, 6),(5, 7, 4, 10))) == set((4, 5))"]
    prompt = build_prompt(p)
    assert "`similar_elements`" in prompt and '"""' not in prompt
