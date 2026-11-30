from router.generation.extraction import extract_code


def test_extracts_python_fenced_block():
    text = "Here you go:\n```python\ndef f(x):\n    return x + 1\n```\nHope that helps."
    assert extract_code(text) == "def f(x):\n    return x + 1"


def test_extracts_generic_fenced_block():
    text = "```\ndef f(x):\n    return x + 1\n```"
    assert extract_code(text) == "def f(x):\n    return x + 1"


def test_falls_back_to_raw_text_when_no_fence():
    text = "def f(x):\n    return x + 1"
    assert extract_code(text) == text


def test_picks_first_fenced_block_when_multiple():
    text = "```python\ndef a(): pass\n```\nand also\n```python\ndef b(): pass\n```"
    assert extract_code(text) == "def a(): pass"


FUNC = "import math\n\nLIMIT = 10\n\ndef f(x):\n    # helper comment\n    assert x >= 0\n    return math.sqrt(x)"


def test_strips_echoed_tests_but_keeps_imports_constants_and_inner_asserts():
    text = f"```python\n{FUNC}\n\n# Test cases\nassert f(4) == 2\nprint(f(9))\n```"
    assert extract_code(text) == FUNC


def test_strips_main_block_and_test_loops():
    text = (f"```python\n{FUNC}\n\nfor a, b in [(4, 2)]:\n    assert f(a) == b\n\n"
            "if __name__ == '__main__':\n    print(f(1))\n```")
    assert extract_code(text) == FUNC


def test_keeps_top_level_loops_that_are_not_tests():
    code = "TABLE = []\nfor i in range(5):\n    TABLE.append(i * i)\n\ndef f(i):\n    return TABLE[i]"
    assert extract_code(f"```python\n{code}\n```") == code


def test_truncated_response_cut_mid_assert():
    # max_tokens hit inside an echoed assert: no closing fence, broken last line
    text = f"```python\n{FUNC}\n\n# Test cases to verify\nassert f(4) == 2\nassert f(16) == [4, 4, 4"
    assert extract_code(text) == FUNC


def test_mistyped_echoed_assert_is_dropped():
    # Mbpp/779: the model's copy of a test is invalid Python
    text = "```python\ndef g():\n    return {}\n\nassert g() == {('white': 1)}\n```"
    assert extract_code(text) == "def g():\n    return {}"


def test_syntax_error_in_function_is_left_for_the_scorer():
    broken = "def f(x)\n    return x"
    assert extract_code(f"```python\n{broken}\n```") == broken
