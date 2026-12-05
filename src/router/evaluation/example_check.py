"""Post-generation check: run the small model's code on the examples written
in the problem's own docstring, and escalate to the large model if any of
them fails.

The examples are part of the prompt -- the router sees them at inference
time, before any hidden test runs -- so this is a legitimate, zero-cost
signal (one sandbox run, no extra model call). It is the "post-generation
cascade" baseline: generate with the small model, check, escalate on failure.

Docstring examples come in several formats in HumanEval:
    >>> f(1, 2)          f(1, 2) == 3        f(1, 2) ==> 3
    3                    f(1, 2) -> 3        f(1, 2) ➞ 3   ...
`extract_examples` parses all of these loosely, then `validate_examples`
keeps only the examples the reference solution itself passes. That filters
out anything mis-parsed, and the benchmark's own typos (e.g. HumanEval/148
writes ("Venus") where it means the tuple ("Venus",)).
"""

from __future__ import annotations

import ast
import doctest
import json
import re
from dataclasses import asdict, dataclass

from router.data.types import Problem
from router.execution.sandbox import run_python_snippet


@dataclass(frozen=True)
class Example:
    expr: str
    """A Python expression calling the function, e.g. "add(1, 2)"."""
    expected: str
    """Python literal source for the expected value, e.g. "3", or -- for a
    doctest whose output isn't a literal -- the expected repr text."""
    is_literal: bool


# --------------------------------------------------------------------------
# Extraction
# --------------------------------------------------------------------------

_SEPARATORS = ("==>", "➞", "=>", "→", "->", "==", "should return", "returns", "return", "=")


def _is_literal(s: str) -> bool:
    try:
        ast.literal_eval(s)
        return True
    except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
        return False


def _balanced_call(text: str, start: int) -> int | None:
    """Index just past the ')' matching the '(' at text[start], skipping
    over string literals. None if unbalanced."""
    depth, i, quote = 0, start, None
    while i < len(text):
        ch = text[i]
        if quote:
            if ch == "\\":
                i += 1
            elif ch == quote:
                quote = None
        elif ch in "\"'":
            quote = ch
        elif ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    return None


def _expected_candidates(rest: str) -> list[str]:
    """Possible expected-value strings from the text after a separator,
    most specific first: the whole rest, the rest without trailing prose
    punctuation, and the value after a final '=' (e.g. '19 - 5 - 6 = 8')."""
    rest = rest.strip()
    cands = [rest, rest.rstrip(" .,;")]
    if "=" in rest:
        cands.append(rest.rsplit("=", 1)[1].strip().rstrip(" .,;"))
    # Trailing comments such as "3  # because ..." or "True (explanation)".
    cands.append(re.split(r"\s+#|\s{2,}|\s+\(", rest, maxsplit=1)[0].rstrip(" .,;"))
    seen, out = set(), []
    for c in cands:
        if c and c not in seen:
            seen.add(c)
            out.append(c)
    return out


def _doctest_examples(prompt: str, entry_point: str) -> list[Example]:
    out = []
    try:
        parsed = doctest.DocTestParser().get_examples(prompt)
    except ValueError:
        return out
    for ex in parsed:
        expr = ex.source.strip()
        # When the docstring ends right after the last example, the parser
        # folds its closing quotes into the expected output: cut them off.
        want = re.split(r'^\s*(?:"""|\'\'\')', ex.want, maxsplit=1, flags=re.M)[0].strip()
        if not want:
            # ">>> f(x) == 3" with no output line: parse it like an inline example.
            out.extend(_inline_examples(expr, entry_point, skip_doctest_lines=False))
            continue
        out.append(Example(expr, want, _is_literal(want)))
    return out


def _for_var_examples(prompt: str, entry_point: str) -> list[Example]:
    """'For lst = [1,2,3] the output should be 14' (single-argument problems)."""
    out = []
    pat = re.compile(r"For\s+\w+\s*=\s*(.+?)\s+the output should be\s+(.+)", re.I)
    for line in prompt.splitlines():
        m = pat.search(line)
        if not m:
            continue
        arg = m.group(1).strip()
        for cand in _expected_candidates(m.group(2)):
            if _is_literal(arg) and _is_literal(cand):
                out.append(Example(f"{entry_point}({arg})", cand, True))
                break
    return out


def _inline_examples(prompt: str, entry_point: str, skip_doctest_lines: bool = True) -> list[Example]:
    out = []
    for line in prompt.splitlines():
        if skip_doctest_lines and ">>>" in line:
            continue  # handled by the doctest parser
        for m in re.finditer(rf"(?<![\w.]){re.escape(entry_point)}\s*\(", line):
            end = _balanced_call(line, m.end() - 1)
            if end is None:
                continue
            expr, after = line[m.start():end].strip(), line[end:]
            for sep in _SEPARATORS:
                sm = re.match(rf"\s*{re.escape(sep)}\s*", after)
                if not sm:
                    continue
                for cand in _expected_candidates(after[sm.end():]):
                    if _is_literal(cand):
                        out.append(Example(expr, cand, True))
                        break
                break
    return out


def _assert_examples(prompt: str, entry_point: str) -> list[Example]:
    """'assert <condition>' lines that call the function but that the
    call-and-separator parser cannot split, e.g. MBPP+'s
    'assert set(f(x)) == set((4, 5))' or 'assert math.isclose(f(x), 1.5)'.
    The whole condition becomes the expression, expected to be True."""
    out = []
    for line in prompt.splitlines():
        s = line.strip()
        if not s.startswith("assert ") or f"{entry_point}(" not in s:
            continue
        if _inline_examples(s, entry_point):
            continue  # already parsed as call == value
        cond = s[len("assert "):].strip()
        try:
            ast.parse(cond, mode="eval")
        except SyntaxError:
            continue
        out.append(Example(cond, "True", True))
    return out


def extract_examples(problem: Problem) -> list[Example]:
    """All examples that look parseable, deduplicated by expression. NOT yet
    validated -- use `validate_examples` before trusting them.

    APPS (stdin/stdout): the statement's sample input/output pairs; `expr`
    holds the input text and `expected` the output text."""
    if problem.benchmark == "apps":
        from router.data.apps import parse_samples
        return [Example(i, o, False) for i, o in dict(parse_samples(problem.prompt)).items()]
    seen, out = set(), []
    found = (
        _doctest_examples(problem.prompt, problem.entry_point)
        + _inline_examples(problem.prompt, problem.entry_point)
        + _for_var_examples(problem.prompt, problem.entry_point)
        + _assert_examples(problem.prompt, problem.entry_point)
    )
    for ex in found:
        if ex.expr not in seen:
            seen.add(ex.expr)
            out.append(ex)
    return out


# --------------------------------------------------------------------------
# Running examples against a candidate implementation
# --------------------------------------------------------------------------

_HARNESS = r'''

import json as __json, math as __math

def __eq(a, b):
    if isinstance(a, float) or isinstance(b, float):
        try:
            return __math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-6)
        except TypeError:
            return False
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return type(a) == type(b) and len(a) == len(b) and all(__eq(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(__eq(a[k], b[k]) for k in a)
    return a == b

__results = []
for __ex in __json.loads(__EXAMPLES):
    try:
        # `math` is available to the example expression itself (e.g.
        # math.isclose in an MBPP+ assert) without leaking into the
        # candidate's own globals, so a missing import still fails.
        __got = eval(__ex["expr"], {**globals(), "math": __math})
    except BaseException as __e:  # noqa: BLE001 -- any crash counts as a failed example
        __results.append({"status": "error", "detail": type(__e).__name__})
        continue
    if __ex["is_literal"]:
        __ok = __eq(__got, eval(__ex["expected"]))
    else:
        __ok = repr(__got).strip() == __ex["expected"].strip()
    __results.append({"status": "pass" if __ok else "fail", "detail": repr(__got)[:200]})
print("__EXAMPLE_RESULTS__" + __json.dumps(__results))
'''


@dataclass
class CheckResult:
    n_examples: int
    n_failed: int
    """Examples that returned a wrong value or raised."""
    crashed: bool
    """The program died before reporting (syntax error, timeout, ...): every
    example counts as failed."""
    detail: str = ""
    statuses: list[str] | None = None
    """Per-example "pass" / "fail" / "error", in order (None if crashed)."""

    @property
    def flagged(self) -> bool:
        """True -> escalate. No examples -> nothing to check -> not flagged."""
        return self.n_examples > 0 and (self.crashed or self.n_failed > 0)


def run_examples(code: str, problem: Problem, examples: list[Example], timeout_s: float = 10.0) -> CheckResult:
    if not examples:
        return CheckResult(0, 0, False, "no examples")
    if not code.strip():
        return CheckResult(len(examples), len(examples), True, "empty candidate")
    if problem.benchmark == "apps":
        return _run_stdio_examples(code, examples, problem.timeout_s)
    payload = json.dumps([asdict(e) for e in examples])
    program = f"{problem.prompt}\n{code}\n\n__EXAMPLES = {payload!r}\n{_HARNESS}"
    res = run_python_snippet(program, timeout_s=timeout_s)
    marker = "__EXAMPLE_RESULTS__"
    line = next((l for l in res.stdout.splitlines() if l.startswith(marker)), None)
    if res.timed_out or line is None:
        why = "timeout" if res.timed_out else (res.stderr.strip().splitlines() or ["crashed"])[-1][:200]
        return CheckResult(len(examples), len(examples), True, why)
    results = json.loads(line[len(marker):])
    failed = [r for r in results if r["status"] != "pass"]
    return CheckResult(
        len(examples), len(failed), False, failed[0]["detail"] if failed else "",
        statuses=[r["status"] for r in results],
    )


def _run_stdio_examples(code: str, examples: list[Example], timeout_s: float) -> CheckResult:
    """APPS: run the program once per sample input and compare its output
    the way the hidden tests are scored. A crash or timeout fails that
    example only (the program may handle other inputs fine)."""
    from router.execution.stdio import outputs_match, run_one

    statuses = []
    for ex in examples:
        res = run_one(code, ex.expr, timeout_s)
        if res.timed_out or res.returncode != 0:
            statuses.append("error")
        else:
            statuses.append("pass" if outputs_match(res.stdout, ex.expected) else "fail")
    failed = sum(st != "pass" for st in statuses)
    first_bad = next((st for st in statuses if st != "pass"), "")
    return CheckResult(len(examples), failed, False, first_bad, statuses=statuses)


def validate_examples(problem: Problem, examples: list[Example] | None = None) -> list[Example]:
    """Keep only examples the reference solution passes. All examples run in
    one sandbox call; if that crashes (e.g. one example hangs), fall back to
    one call per example so a single bad example can't drop the rest."""
    examples = extract_examples(problem) if examples is None else examples
    if not examples:
        return []
    # APPS answers are whole programs; elsewhere the prompt carries the imports
    # and helpers the reference relies on.
    reference = problem.canonical_solution if problem.benchmark == "apps" else problem.prompt + problem.canonical_solution
    res = run_examples(reference, problem, examples)
    if res.statuses is not None:
        return [ex for ex, s in zip(examples, res.statuses) if s == "pass"]
    return [ex for ex in examples if not run_examples(reference, problem, [ex]).flagged]
