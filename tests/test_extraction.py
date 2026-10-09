from CMSC848N_final_project.src.router.generation.extraction import extract_code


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
