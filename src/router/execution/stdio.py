"""Running stdin/stdout programs (APPS) against input/output test pairs.

Each test runs the program as its own sandboxed subprocess with the test's
input on stdin, so programs that read with `input()`, `sys.stdin`,
`sys.stdin.buffer` or `open(0)` all work.

Output comparison follows the official APPS evaluator
(github.com/hendrycks/apps, eval/testing_util.py) in what it accepts as the
same answer: whitespace differences (trailing spaces, blank lines, line
breaks vs spaces) and numbers equal up to a small tolerance. It does NOT
copy that evaluator's last fallback, which compares the outputs as unordered
SETS of words: that accepts wrong answers printing the right numbers in the
wrong order, and every wrong answer counted as a pass is label noise here.

Python 3.11+ refuses to convert integers with more than 4300 digits to or
from text; some APPS problems print such numbers (the reference solutions
were written for older Pythons), so each program runs with that limit off.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from router.execution.sandbox import SandboxResult, run_python_snippet

TEST_TIMEOUT_S = 4.0
"""Per-test time limit, the same as the official APPS evaluator."""
_PRELUDE = "import sys as _sys_apps\n_sys_apps.set_int_max_str_digits(0)\ndel _sys_apps\n"


def _tokens(text: str) -> list[str]:
    return text.split()


def _num(tok: str) -> float | None:
    try:
        x = float(tok)
    except ValueError:
        return None
    return x if math.isfinite(x) else None


def outputs_match(got: str, expected: str) -> bool:
    """Same answer up to whitespace, and numbers up to rel 1e-5 / abs 1e-6
    (the official evaluator uses numpy.allclose's defaults, rel 1e-5)."""
    if got.strip() == expected.strip():
        return True
    a, b = _tokens(got), _tokens(expected)
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if x == y:
            continue
        fx, fy = _num(x), _num(y)
        if fx is None or fy is None or not math.isclose(fx, fy, rel_tol=1e-5, abs_tol=1e-6):
            return False
    return True


@dataclass
class StdioResult:
    n_tests: int
    n_passed: int
    n_run: int
    reason: str
    """"ok", "wrong answer", "runtime error", "timeout" or "no tests" (first failure)."""
    sandbox: SandboxResult | None = None
    """Sandbox result of the first failing test (or the last test run)."""

    @property
    def passed(self) -> bool:
        return self.n_tests > 0 and self.n_passed == self.n_tests


def run_one(code: str, stdin: str, timeout_s: float = TEST_TIMEOUT_S) -> SandboxResult:
    return run_python_snippet(_PRELUDE + code, timeout_s=timeout_s, stdin=stdin)


def run_io_tests(code: str, inputs: list[str], outputs: list[str],
                 timeout_s: float = TEST_TIMEOUT_S, stop_on_fail: bool = True) -> StdioResult:
    """Run `code` on every (input, output) pair. With `stop_on_fail` the first
    failing test ends the run (enough to know the program does not pass)."""
    if not inputs:
        return StdioResult(0, 0, 0, "no tests")
    passed, run, first_fail, last = 0, 0, None, None
    for stdin, expected in zip(inputs, outputs):
        res = run_one(code, stdin, timeout_s)
        run += 1
        last = res
        if res.timed_out:
            why = "timeout"
        elif res.returncode != 0:
            why = "runtime error"
        elif not outputs_match(res.stdout, expected):
            why = "wrong answer"
        else:
            passed += 1
            continue
        if first_fail is None:
            first_fail = (why, res)
        if stop_on_fail:
            break
    if first_fail is None:
        return StdioResult(len(inputs), passed, run, "ok", last)
    return StdioResult(len(inputs), passed, run, first_fail[0], first_fail[1])
