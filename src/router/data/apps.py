"""APPS (Hendrycks et al., 2021; github.com/hendrycks/apps): competitive-
programming problems solved by a stdin/stdout Python program.

We use the introductory and interview levels (the competition level is too
hard for 1.5B/7B models to carry a routing signal), only stdin/stdout
problems (not the LeetCode-style call-based ones), and only problems whose
reference solution passes its own tests. Difficulty becomes the problem's
tag, a natural group for group-conditional thresholds.

Two steps:
  1. `prepare_apps` (run once, `python -m router.cli.prepare_apps`): reads the
     raw Hugging Face files (data/cache/apps/{test,train}.jsonl, from
     huggingface.co/datasets/codeparrot/apps), filters, validates a
     reference solution per problem in the sandbox, and writes the much
     smaller data/cache/apps/apps_prepared.jsonl plus a report.
  2. `load_apps` (what the pipeline calls): reads the prepared file.

Each prepared problem keeps at most MAX_TESTS hidden tests and drops tests
whose input or output is larger than MAX_TEST_CHARS (a few APPS tests are
megabytes long), so one scoring run stays bounded.

The statement's own sample input/output pairs (the "Examples" section) are
what the example check runs: `parse_samples` reads the formats used by the
APPS source sites (Codeforces, AtCoder, CodeChef, Kattis, HackerRank, ...),
and the example check keeps only pairs the reference solution passes.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from router.data.types import Problem

LEVELS = ("introductory", "interview")
MIN_TESTS = 5
MAX_TESTS = 50
MAX_TEST_CHARS = 100_000
PREPARED = "apps_prepared.jsonl"

# A line that marks the start of a sample input or output, in any of the
# source sites' styles: "Input", "Output:", "Sample Input 1:", "Example Output",
# "-----Sample Input-----", "=====Sample Output=====", "Sample Input #2".
_MARK = re.compile(
    r"^\s*[-=]*\s*(?P<pre>sample|example)?\s*(?P<kind>input|output)s?\s*(?:#?\s*\d+)?\s*:?\s*[-=]*\s*$",
    re.I,
)
# A section header such as "-----Examples-----", "=====Note=====".
_HEADER = re.compile(r"^\s*(?:-{3,}|={3,})\s*(?P<name>.*?)\s*(?:-{3,}|={3,})\s*$")
_STOP_WORDS = re.compile(r"^\s*(explanation|note|notes|hint|constraints|scoring|subtasks?)\b.*:?\s*$", re.I)


def _clean(lines: list[str]) -> str:
    while lines and not lines[0].strip():
        lines = lines[1:]
    while lines and not lines[-1].strip():
        lines = lines[:-1]
    return "\n".join(l.rstrip() for l in lines) + "\n" if lines else ""


def parse_samples(question: str) -> list[tuple[str, str]]:
    """(input, output) sample pairs from a statement, in order.

    Collecting starts at the first sample/example header or marker (so the
    "-----Input-----" FORMAT section of a Codeforces statement is not taken
    for a sample). An output block ends at its first blank line, or at the
    next marker / header / "Explanation"-style line."""
    pairs: list[tuple[str, str]] = []
    started = False
    mode: str | None = None          # "input" | "output" | None
    cur_in: list[str] = []
    cur_out: list[str] = []

    def flush():
        nonlocal cur_in, cur_out
        if cur_in or cur_out:
            i, o = _clean(cur_in), _clean(cur_out)
            if i and o:
                pairs.append((i, o))
        cur_in, cur_out = [], []

    for line in question.splitlines():
        m = _MARK.match(line)
        h = _HEADER.match(line)
        if not started:
            if (m and m.group("pre")) or (h and re.search(r"example|sample", h.group("name"), re.I)):
                started = True
            else:
                continue
        if m:
            kind = m.group("kind").lower()
            if kind == "input":
                flush()
                mode = "input"
            else:
                mode = "output"
            continue
        if h or _STOP_WORDS.match(line):
            if mode == "output":
                flush()
            mode = None
            continue
        if mode == "input":
            cur_in.append(line)
        elif mode == "output":
            if not line.strip() and any(l.strip() for l in cur_out):
                flush()
                mode = None
                continue
            cur_out.append(line)
    if mode == "output":
        flush()
    return pairs


def _as_text(x) -> str:
    """APPS stores a few inputs/outputs as lists of lines or as numbers."""
    if isinstance(x, list):
        return "\n".join(_as_text(v) for v in x)
    return x if isinstance(x, str) else str(x)


def _raw_rows(path: Path):
    sys.set_int_max_str_digits(0)   # some test values have thousands of digits
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def candidates(raw_dir: Path, splits=("test",), levels=LEVELS, min_tests: int = MIN_TESTS,
               max_tests: int = MAX_TESTS, max_test_chars: int = MAX_TEST_CHARS):
    """Raw problems that pass the cheap filters (no sandbox yet), as dicts
    ready for reference validation; plus counts of what was dropped why."""
    dropped: dict[str, int] = {}
    drop = lambda why: dropped.__setitem__(why, dropped.get(why, 0) + 1)
    out = []
    for split in splits:
        for r in _raw_rows(raw_dir / f"{split}.jsonl"):
            if r["difficulty"] not in levels:
                drop(f"level {r['difficulty']}")
                continue
            io = json.loads(r["input_output"]) if r["input_output"] else {}
            if io.get("fn_name") or (r.get("starter_code") or "").strip():
                drop("call-based")
                continue
            tests = [(_as_text(i), _as_text(o)) for i, o in zip(io.get("inputs", []), io.get("outputs", []))]
            tests = [(i, o) for i, o in tests if len(i) <= max_test_chars and len(o) <= max_test_chars]
            if len(tests) < min_tests:
                drop(f"fewer than {min_tests} tests")
                continue
            sols = json.loads(r["solutions"]) if r["solutions"] else []
            if not sols:
                drop("no reference solution")
                continue
            out.append({
                "task_id": f"APPS/{split}-{int(r['id']):04d}",
                "split": split,
                "difficulty": r["difficulty"],
                "url": r.get("url", ""),
                "question": r["question"],
                "solutions": sols[:5],
                "inputs": [i for i, _ in tests[:max_tests]],
                "outputs": [o for _, o in tests[:max_tests]],
                "n_tests_raw": len(io.get("inputs", [])),
            })
    return out, dropped


def to_problem(row: dict) -> Problem:
    return Problem(
        task_id=row["task_id"],
        prompt=row["question"],
        canonical_solution=row["solution"],
        test=json.dumps({"inputs": row["inputs"], "outputs": row["outputs"]}),
        entry_point="",
        tags=[row["difficulty"]],
        benchmark="apps",
        timeout_s=4.0,   # per test, as in the official APPS evaluator
    )


def load_apps(cache_dir: str | Path = "data/cache", limit: int | None = None,
              with_groups: bool = False) -> list[Problem]:
    """Problems from the prepared file. Tags are the APPS difficulty level
    (always attached: it is the benchmark's own label, so `with_groups` is
    accepted only for the common loader signature)."""
    path = Path(cache_dir) / "apps" / PREPARED
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found: download test.jsonl (and train.jsonl) from "
            "huggingface.co/datasets/codeparrot/apps into data/cache/apps/, then run "
            "`python -m router.cli.prepare_apps`"
        )
    problems = [to_problem(r) for r in _raw_rows(path)]
    return problems if limit is None else problems[:limit]
