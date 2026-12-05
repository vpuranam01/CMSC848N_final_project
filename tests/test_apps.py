import json

from router.data.apps import _as_text, parse_samples, to_problem
from router.evaluation.example_check import extract_examples, run_examples, validate_examples
from router.execution import score_candidate
from router.execution.stdio import outputs_match, run_io_tests
from router.generation import build_prompt, extract_code_for

CODEFORCES = """Count the brackets.

-----Input-----

The only line contains a string.

-----Output-----

Print one integer.

-----Examples-----
Input
|[a:b:|]

Output
4

Input
|]:[|:]

Output
-1
"""

ATCODER = """Find the area.

-----Constraints-----
 - 1 <= N <= 100

-----Input-----
Input is given from Standard Input.

-----Sample Input-----
5 6
1 2 0

-----Sample Output-----
13

The area of the region is 13.
"""

CODECHEF = """Chef jumps.

-----Example-----
Input:
0

Output:
yes

Input:
2

Output:
no

-----Explanation-----
The first reached points are 0 and 1.
"""

KATTIS = """Sort them.
----
Sample Input 1:
7 1
1 2 3
Sample Output 1:
7

Sample Input 2:
7 2
1 2 3
Sample Output 2:
Smaller
"""


def test_parse_samples_site_formats():
    assert parse_samples(CODEFORCES) == [("|[a:b:|]\n", "4\n"), ("|]:[|:]\n", "-1\n")]
    assert parse_samples(ATCODER) == [("5 6\n1 2 0\n", "13\n")]
    assert parse_samples(CODECHEF) == [("0\n", "yes\n"), ("2\n", "no\n")]
    assert parse_samples(KATTIS) == [("7 1\n1 2 3\n", "7\n"), ("7 2\n1 2 3\n", "Smaller\n")]


def test_parse_samples_ignores_format_sections_and_missing_samples():
    assert parse_samples("-----Input-----\nn\n-----Output-----\nanswer\n") == []


def test_outputs_match():
    assert outputs_match("1 2\n3\n", "1 2 3")
    assert outputs_match("0.3333333\n", "0.33333333333")
    assert outputs_match("YES  \n\n", "YES")
    assert not outputs_match("2 1 3", "1 2 3")      # order matters (unlike APPS's set fallback)
    assert not outputs_match("1 2", "1 2 3")
    assert not outputs_match("yes", "YES")


def test_as_text():
    assert _as_text(["1 2", "3"]) == "1 2\n3"
    assert _as_text(5) == "5"


SUM = "a, b = map(int, input().split())\nprint(a + b)\n"


def test_run_io_tests_pass_fail_and_input_styles():
    ins, outs = ["1 2\n", "5 7\n"], ["3\n", "12\n"]
    assert run_io_tests(SUM, ins, outs).passed
    r = run_io_tests("print(3)\n", ins, outs)
    assert not r.passed and r.reason == "wrong answer" and r.n_run == 2
    assert run_io_tests("import sys\na, b = map(int, sys.stdin.buffer.read().split())\nprint(a + b)\n", ins, outs).passed
    assert run_io_tests("a, b = map(int, open(0).read().split())\nprint(a + b)\n", ins, outs).passed
    assert run_io_tests("raise ValueError\n", ins, outs).reason == "runtime error"


def test_run_io_tests_timeout_and_big_ints():
    assert run_io_tests("while True: pass\n", ["1\n"], ["1\n"], timeout_s=1.0).reason == "timeout"
    big = "9" * 5000
    assert run_io_tests("print(int(input()) + 1)\n", [big + "\n"], ["1" + "0" * 5000 + "\n"]).passed


def _problem(question=CODEFORCES, solution=SUM, tests=(["1 2\n", "5 7\n"], ["3\n", "12\n"])):
    return to_problem({"task_id": "APPS/test-0001", "difficulty": "introductory", "question": question,
                       "solution": solution, "inputs": list(tests[0]), "outputs": list(tests[1])})


def test_score_candidate_apps():
    p = _problem()
    assert p.benchmark == "apps" and p.tags == ["introductory"]
    assert score_candidate(SUM, p).passed
    s = score_candidate("print(0)\n", p)
    assert not s.passed and s.reason == "wrong answer"
    assert not score_candidate("", p).passed


def test_extract_code_for_keeps_program_entry_points():
    p = _problem()
    text = "```python\ndef main():\n    print(sum(map(int, input().split())))\n\nif __name__ == '__main__':\n    main()\n```"
    code = extract_code_for(p, text)
    assert "main()" in code.splitlines()[-1]
    assert score_candidate(code, p).passed


def test_example_check_apps():
    q = "Add two numbers.\n\n-----Example-----\nInput\n1 2\n\nOutput\n3\n"
    p = _problem(question=q)
    assert [(e.expr, e.expected) for e in extract_examples(p)] == [("1 2\n", "3\n")]
    ex = validate_examples(p)
    assert len(ex) == 1
    assert not run_examples(SUM, p, ex).flagged
    assert run_examples("print(4)\n", p, ex).flagged
    assert run_examples("raise SystemExit(1)\n", p, ex).flagged


def test_validate_examples_drops_samples_the_reference_fails():
    q = "Add.\n\n-----Example-----\nInput\n1 2\n\nOutput\n3\n\nInput\n2 2\n\nOutput\n5\n"
    assert [e.expr for e in validate_examples(_problem(question=q))] == ["1 2\n"]


def test_apps_prompt():
    prompt = build_prompt(_problem())
    assert "standard input" in prompt and "Count the brackets." in prompt


def test_test_payload_roundtrip():
    p = _problem()
    assert json.loads(p.test) == {"inputs": ["1 2\n", "5 7\n"], "outputs": ["3\n", "12\n"]}
