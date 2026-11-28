"""Docstring-example extraction and checking (evaluation.example_check)."""

from router.data.types import Problem
from router.evaluation.example_check import extract_examples, run_examples, validate_examples


def _problem(doc: str, body: str = "    return a + b\n", entry: str = "add") -> Problem:
    return Problem(
        task_id="t/0",
        prompt=f"def {entry}(a, b):\n    \"\"\"Add two numbers.\n{doc}\n    \"\"\"\n",
        canonical_solution=body,
        test="",
        entry_point=entry,
    )


def _exprs(p):
    return [(e.expr, e.expected) for e in extract_examples(p)]


def test_doctest_examples_and_closing_quotes_are_stripped():
    p = _problem("    >>> add(1, 2)\n    3\n    >>> add(2, 2)\n    4")
    assert _exprs(p) == [("add(1, 2)", "3"), ("add(2, 2)", "4")]


def test_doctest_with_equality_and_no_output_line():
    p = _problem("    >>> add(1, 2) == 3\n    >>> add(0, 0) == 0")
    assert _exprs(p) == [("add(1, 2)", "3"), ("add(0, 0)", "0")]


def test_inline_separators_and_trailing_arithmetic():
    p = _problem(
        "    add(1, 2) == 3\n"
        "    add(2, 3) ==> 5\n"
        "    add(3, 3) ➞ 6\n"
        "    add(4, 1) -> 4 + 1 = 5\n"
        "    add(\"a, b\", \"c\") => \"a, bc\""
    )
    assert _exprs(p) == [
        ("add(1, 2)", "3"),
        ("add(2, 3)", "5"),
        ("add(3, 3)", "6"),
        ("add(4, 1)", "5"),
        ('add("a, b", "c")', '"a, bc"'),
    ]


def test_for_var_the_output_should_be_format():
    p = Problem(
        task_id="t/1",
        prompt='def total(lst):\n    """Sum.\n    For lst = [1,2,3] the output should be 6\n    """\n',
        canonical_solution="    return sum(lst)\n",
        test="",
        entry_point="total",
    )
    assert _exprs(p) == [("total([1,2,3])", "6")]


def test_validation_drops_examples_the_reference_fails():
    p = _problem("    >>> add(1, 2)\n    3\n    >>> add(1, 1)\n    5")  # second is wrong
    assert [e.expr for e in validate_examples(p)] == ["add(1, 2)"]


def test_run_examples_flags_wrong_crashing_and_passes_correct():
    p = _problem("    >>> add(1, 2)\n    3")
    ex = validate_examples(p)
    assert not run_examples("def add(a, b):\n    return a + b\n", p, ex).flagged
    assert run_examples("def add(a, b):\n    return a - b\n", p, ex).flagged
    assert run_examples("def add(a, b):\n    return math.inf\n", p, ex).flagged  # NameError
    assert run_examples("def add(a, b)\n    return a\n", p, ex).flagged  # SyntaxError -> crashed
    assert run_examples("", p, ex).flagged


def test_no_examples_means_not_flagged():
    p = _problem("    No examples here.")
    assert validate_examples(p) == []
    assert not run_examples("def add(a, b):\n    return 0\n", p, []).flagged


def test_tuple_vs_list_and_float_tolerance():
    p = _problem("    >>> add((1,), (2,))\n    (1, 2)\n    >>> add(0.1, 0.2)\n    0.3")
    ex = validate_examples(p)
    assert len(ex) == 2
    assert run_examples("def add(a, b):\n    return list(a) + list(b) if isinstance(a, tuple) else a + b\n", p, ex).flagged
