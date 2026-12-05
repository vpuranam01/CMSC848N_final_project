"""Pulls a Python code block out of a model's raw chat response.

Besides finding the code block, `extract_code` removes the model's own test
code at module level (`assert ...` lines, bare calls like `print(f(3))`, and
`if __name__ == "__main__":` blocks). Models often paste the prompt's tests
back into their answer even when told not to; MBPP prompts show three asserts,
and on the Nexus 0.5B run 277 of 846 MBPP answers echoed them. Echoed tests
can only turn a correct function into a failure (the benchmark's own tests
still run afterwards, so they never make a wrong one pass): a mistyped copy is
a SyntaxError (Mbpp/779), and long copies run into max_tokens, cutting the
response off mid-assert before its closing fence. This is the same idea as
the "sanitize" step in standard code-benchmark harnesses (e.g. EvalPlus).
"""

from __future__ import annotations

import ast
import re

_FENCED_PYTHON = re.compile(r"```(?:python|py)\s*\n(.*?)```", re.DOTALL)
_FENCED_ANY = re.compile(r"```\s*\n?(.*?)```", re.DOTALL)
# A response cut off by max_tokens: opening fence, no closing one.
_UNCLOSED_FENCE = re.compile(r"```(?:python|py)?[ \t]*\n(.*)\Z", re.DOTALL)
# Where top-level test code starts, used only to cut a truncated tail.
_TEST_LINE = re.compile(r"^(assert\b|print\(|if __name__\b|# ?[Tt]est)")


def _find_block(text: str) -> str:
    for pattern in (_FENCED_PYTHON, _FENCED_ANY, _UNCLOSED_FENCE):
        match = pattern.search(text)
        if match:
            return match.group(1).strip()
    return text.strip()


def _is_test_code(node: ast.stmt) -> bool:
    if isinstance(node, (ast.Assert, ast.Expr)):
        return True
    if isinstance(node, ast.If) and "__name__" in ast.unparse(node.test):
        return True
    if isinstance(node, (ast.For, ast.While)):   # e.g. `for case in cases: assert ...`
        return any(
            isinstance(n, ast.Assert)
            or (isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "print")
            for n in ast.walk(node)
        )
    return False


def strip_test_code(code: str) -> str:
    """Remove module-level test code, keeping imports, definitions, constants
    and comments. If the code doesn't parse even after cutting a truncated
    test tail, it is returned unchanged, so a genuine syntax error in the
    model's function is still scored as a failure."""
    lines = code.splitlines()
    try:
        tree = ast.parse(code)
    except SyntaxError:
        # Cut at the first top-level test line (e.g. an assert cut off
        # mid-line by max_tokens) and try again; never cut anything else.
        cut = next((i for i, l in enumerate(lines) if _TEST_LINE.match(l)), None)
        if cut is None:
            return code
        lines = lines[:cut]
        try:
            tree = ast.parse("\n".join(lines))
        except SyntaxError:
            return code

    drop: set[int] = set()
    for node in tree.body:
        if _is_test_code(node):
            drop.update(range(node.lineno - 1, node.end_lineno))
    kept = [l for i, l in enumerate(lines) if i not in drop]
    while kept and (not kept[-1].strip() or kept[-1].startswith("#")):
        kept.pop()   # e.g. a dangling "# Test cases" header
    return "\n".join(kept).strip()


def extract_code(text: str, strip_tests: bool = True) -> str:
    """Extract code from a model response.

    Tries, in order: a ```python fenced block, any fenced block, an unclosed
    fence (truncated response), then falls back to the raw text (some models
    omit fences entirely). Module-level test code is then stripped, unless
    `strip_tests=False`: a stdin/stdout program (APPS) IS module-level code
    (`main()`, `if __name__ == "__main__":`, top-level loops that print), so
    nothing may be removed from it. Use `extract_code_for(problem, text)`.
    """
    block = _find_block(text)
    return strip_test_code(block) if strip_tests else block


def extract_code_for(problem, text: str) -> str:
    """`extract_code` with the right setting for the problem's benchmark."""
    return extract_code(text, strip_tests=getattr(problem, "benchmark", "") != "apps")
