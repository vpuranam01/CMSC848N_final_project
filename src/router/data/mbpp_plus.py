"""Loader for MBPP+ (EvalPlus, v0.2.0): 378 "write a Python function"
problems, each with its original MBPP tests (`base_input`) and many extra
EvalPlus tests (`plus_input`).

Each task becomes the same `Problem` HumanEval uses, so the existing
generate -> extract -> score pipeline runs unchanged:
  - `prompt` is the task's docstring: one sentence plus ONE visible example
    assert. The visible assert is the only test the router could see before
    running hidden tests, so it is what the docstring-example cascade uses.
  - `test` defines `check(candidate)`, which runs the reference solution
    and the candidate on every base + plus input and compares outputs, as
    EvalPlus does (it computes expected outputs from the reference too).
    The reference runs in its own namespace, so it cannot overwrite or help
    the candidate, and with the task's `contract` (input-type asserts)
    inserted, so inputs the task itself calls invalid are skipped -- a few
    tasks' data has such inputs (Mbpp/267 stores some ints as floats;
    Mbpp/734's inputs were saved after the reference emptied them).

The data file is cached at data/cache/MbppPlus.jsonl (or .jsonl.gz) and
downloaded from the official EvalPlus release if missing.
"""

from __future__ import annotations

import gzip
import inspect
import json
import re
from pathlib import Path

import requests

from router.data import mbpp_plus_inputs
from router.data.types import Problem

_SOURCE_URL = "https://github.com/evalplus/mbppplus_release/releases/download/v0.2.0/MbppPlus.jsonl.gz"
TIMEOUT_S = 60.0
"""Per-problem time limit for running all of a task's tests. Higher than
HumanEval's 10s: some tasks have hundreds of plus inputs, and every input
also runs the reference solution (the slowest references take ~16s alone)."""
SET_EQ_TASKS = frozenset({
    "similar_elements", "find_char_long", "common_in_nested_lists", "extract_singly",
    "larg_nnum", "intersection_array", "find_dissimilar", "Diff",
})
"""Tasks EvalPlus compares as sets (order and container type don't matter;
the prompts wrap the call in set(...)). Same list as EvalPlus's
MBPP_OUTPUT_SET_EQ_TASKS, matched by function name."""
NOT_NONE_TASKS = frozenset({"check_str", "text_match_three", "text_starta_endb"})
"""Regex tasks EvalPlus compares by whether there was a match (EvalPlus's
MBPP_OUTPUT_NOT_NONE_TASKS)."""
TIMEOUT_OVERRIDES = {"Mbpp/599": 300.0}
"""Tasks whose reference alone needs longer (Mbpp/599 sums ranges up to ~1e8)."""


def _data_path(cache_dir: Path) -> Path:
    for name in ("MbppPlus.jsonl", "MbppPlus.jsonl.gz"):
        if (cache_dir / name).exists():
            return cache_dir / name
    cache_dir.mkdir(parents=True, exist_ok=True)
    resp = requests.get(_SOURCE_URL, timeout=60)
    resp.raise_for_status()
    path = cache_dir / "MbppPlus.jsonl.gz"
    path.write_bytes(resp.content)
    return path


def _read_rows(path: Path) -> list[dict]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


_HARNESS = '''
import copy as _copy, json as _json, math as _math, re as _re

{deserializer}

_REF_SRC = {ref_src!r}
_ENTRY = {entry!r}
_ATOL = {atol!r}
_SET_EQ_TASK = {set_eq_task!r}
_NOT_NONE_TASK = {not_none_task!r}
_INPUTS = deserialize_inputs({task_num}, _json.loads({inputs!r}))


def _is_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _same(out, exp):
    # Regex tasks ("check whether the string matches ...") return re.Match
    # objects or None, which never compare equal to each other or to bools;
    # what matters is whether there was a match.
    _matchy = (_re.Match, type(None), bool)
    if _NOT_NONE_TASK and isinstance(out, _matchy) and isinstance(exp, _matchy):
        return bool(out) == bool(exp)
    try:
        if out == exp:
            return True
    except Exception:
        return False
    if _is_num(out) and _is_num(exp) and (isinstance(out, float) or isinstance(exp, float)):
        if _math.isnan(out) and _math.isnan(exp):
            return True
        return _math.isclose(out, exp, rel_tol=1e-7, abs_tol=max(_ATOL, 1e-6))
    if isinstance(out, (list, tuple)) and type(out) is type(exp) and len(out) == len(exp):
        return all(_same(a, b) for a, b in zip(out, exp))
    return False


# Capture the candidate now: the scorer appends `check(<entry_point>)`, and a
# task whose function is itself named `check` (Mbpp/56) would otherwise be
# shadowed by the definition below.
_CANDIDATE = globals().get(_ENTRY)


def check(_ignored=None):
    candidate = _CANDIDATE
    if candidate is None:
        raise NameError(f"the answer does not define {{_ENTRY}}")
    ns = {{}}
    exec(_REF_SRC, ns)
    ref = ns[_ENTRY]
    checked = 0
    for i, args in enumerate(_INPUTS):
        try:
            expected = ref(*_copy.deepcopy(args))
        except Exception:
            # The reference runs with the task's contract (input-type
            # asserts), so this skips inputs the task itself calls invalid.
            continue
        got = candidate(*_copy.deepcopy(args))
        if _SET_EQ_TASK:
            try:
                ok = set(got) == set(expected)
            except TypeError:
                ok = False
        else:
            ok = _same(got, expected)
        assert ok, f"input #{{i}}: expected {{expected!r:.200}}, got {{got!r:.200}}"
        checked += 1
    assert checked > 0, "no usable test inputs"
'''


def build_test(row: dict) -> str:
    inputs = list(row["base_input"]) + list(row["plus_input"])
    return _HARNESS.format(
        deserializer=inspect.getsource(mbpp_plus_inputs),
        ref_src=reference_with_contract(row) or row["canonical_solution"],
        entry=row["entry_point"],
        atol=float(row.get("atol") or 0),
        set_eq_task=row["entry_point"] in SET_EQ_TASKS,
        not_none_task=row["entry_point"] in NOT_NONE_TASKS,
        task_num=int(row["task_id"].rsplit("/", 1)[1]),
        inputs=json.dumps(inputs),
    )


def load_mbpp_plus(
    cache_dir: str | Path = "data/cache", limit: int | None = None, with_groups: bool = False
) -> list[Problem]:
    """`with_groups` is accepted for the common loader signature; MBPP+ has no group labels."""
    rows = _read_rows(_data_path(Path(cache_dir)))
    problems = []
    for row in rows[:limit] if limit else rows:
        problems.append(
            Problem(
                task_id=row["task_id"],
                prompt=row["prompt"],
                canonical_solution=row["canonical_solution"],
                test=build_test(row),
                entry_point=row["entry_point"],
                benchmark="mbpp_plus",
                timeout_s=TIMEOUT_OVERRIDES.get(row["task_id"], TIMEOUT_S),
            )
        )
    return problems


# --------------------------------------------------------------------------
# Checking the input conversion against each task's contract
# --------------------------------------------------------------------------

def reference_with_contract(row: dict) -> str | None:
    """The reference solution with the task's input-type asserts inserted
    right after its `def <entry_point>(...):` line, or None if that line
    cannot be found."""
    src, contract = row["canonical_solution"], row.get("contract") or ""
    m = re.search(rf"^([ \t]*)def\s+{re.escape(row['entry_point'])}\s*\(.*?\)\s*(->[^:]*)?:[ \t]*\n",
                  src, re.M | re.S)
    if not m:
        return None
    # The contract is already indented to match the function body (tabs or
    # spaces); insert it verbatim.
    inserted = contract.lstrip("\n")
    if inserted and not inserted.endswith("\n"):
        inserted += "\n"
    return src[: m.end()] + inserted + src[m.end():]


def check_input_contracts(cache_dir: str | Path = "data/cache") -> dict[str, str]:
    """Run each task's reference-with-contract on all its converted inputs.
    Returns {task_id: problem} for tasks where some input violates the
    contract (meaning the conversion in mbpp_plus_inputs is wrong for that
    task) or the check could not run. Empty dict = all conversions match."""
    from router.execution.sandbox import run_python_snippet

    rows = _read_rows(_data_path(Path(cache_dir)))
    problems: dict[str, str] = {}
    for row in rows:
        ref = reference_with_contract(row)
        if ref is None:
            problems[row["task_id"]] = "could not locate the def line"
            continue
        inputs = list(row["base_input"]) + list(row["plus_input"])
        program = (
            "import json, copy\n"
            + inspect.getsource(mbpp_plus_inputs)
            + f"\n{ref}\n"
            + f"bad = 0\n"
            + f"for args in deserialize_inputs({int(row['task_id'].rsplit('/', 1)[1])}, json.loads({json.dumps(inputs)!r})):\n"
            + f"    try:\n        {row['entry_point']}(*copy.deepcopy(args))\n"
            + f"    except AssertionError as e:\n        if 'invalid inputs' in str(e): bad += 1\n"
            + f"    except Exception:\n        pass\n"
            + "print('BAD', bad)\n"
        )
        res = run_python_snippet(program, timeout_s=60)
        out = res.stdout.strip().splitlines()
        if res.timed_out or not out or not out[-1].startswith("BAD"):
            problems[row["task_id"]] = "timeout" if res.timed_out else (res.stderr.strip().splitlines() or ["crashed"])[-1]
        elif out[-1] != "BAD 0":
            problems[row["task_id"]] = f"{out[-1].split()[1]} inputs violate the contract"
    return problems
