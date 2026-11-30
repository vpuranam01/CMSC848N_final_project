"""Loader for MBPP (Mostly Basic Python Problems, Austin et al. 2021).

We use the original "full" release (974 problems) minus task_ids 1-10, which
the MBPP paper reserves as few-shot prompt examples, and minus four broken
problems (`_EXCLUDED_IDS`): 960 problems. 367 and 927's test setup builds
trees with a `Node` class that exists only in the hidden reference solution,
so no candidate can pass; 180 and 493 compare floats for exact equality to
15+ digits, so the outcome depends on the math library and on the exact
formula rather than on whether the code is correct (the reference solution
itself fails them on macOS). They are
added to HumanEval's 164 to give calibration and per-group thresholds a
usable sample size (see MIDTERM_REPORT.md / README.md on HumanEval's n).

Each MBPP problem is a one-line natural-language description plus three
`assert` tests. Following the MBPP paper's standard prompt, the tests are
shown to the model: they are the only place the required function name and
call signature appear. The same three tests are the scoring oracle
(`challenge_test_list` is not used, as in most MBPP evaluations).

To reuse the HumanEval scoring path unchanged (`execution.scorer` runs
`candidate + test + "check(entry_point)"`), `Problem.test` is MBPP's asserts
at module level followed by a no-op `check`. The asserts are NOT wrapped in
`check()`: several MBPP solutions define their own function named `check`
(e.g. Mbpp/56), which a wrapper of that name would shadow.

Group labels: MBPP has no topic tags, so data/labels/mbpp_groups.json holds
single-rater LLM labels in the same 5-group taxonomy as
data/labels/humaneval_groups.json (see its `_meta`).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import requests

from router.data.types import Problem

_SOURCE_URL = (
    "https://raw.githubusercontent.com/google-research/google-research/master/mbpp/mbpp.jsonl"
)
_GROUP_LABELS_PATH = Path(__file__).resolve().parents[3] / "data" / "labels" / "mbpp_groups.json"
_FEW_SHOT_IDS = range(1, 11)   # reserved as prompt examples by the MBPP paper
_EXCLUDED_IDS = {
    367, 927,   # test setup needs a `Node` class the prompt never shows
    180, 493,   # exact float equality to 15+ digits: platform/formula dependent
}
_DEF_RE = re.compile(r"^def\s+(\w+)\s*\(", re.MULTILINE)


def _download(cache_path: Path) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    resp = requests.get(_SOURCE_URL, timeout=60)
    resp.raise_for_status()
    tmp = cache_path.with_suffix(".tmp")
    tmp.write_bytes(resp.content)
    tmp.replace(cache_path)


def load_mbpp_group_labels(path: str | Path | None = None) -> dict[str, str]:
    """{task_id: group} from data/labels/mbpp_groups.json, or {} if absent."""
    p = Path(path) if path is not None else _GROUP_LABELS_PATH
    if not p.exists():
        return {}
    return json.loads(p.read_text())["labels"]


def _entry_point(code: str, tests: list[str]) -> str:
    """The function the tests call: the first `def` in the reference
    solution whose name appears in the first test (reference solutions
    sometimes define helpers before the main function)."""
    names = _DEF_RE.findall(code)
    for name in names:
        if re.search(rf"\b{re.escape(name)}\s*\(", tests[0]):
            return name
    if names:
        return names[0]
    raise ValueError(f"no function definition in reference code: {code[:80]!r}")


def mbpp_prompt(text: str, tests: list[str]) -> str:
    tests_block = "\n".join(tests)
    return f"{text.strip()}\nYour code should pass these tests:\n\n{tests_block}\n"


def mbpp_check(setup: str, tests: list[str]) -> str:
    asserts = "\n".join(t.replace("\r\n", "\n").strip() for t in tests)
    setup = setup.replace("\r\n", "\n").strip()
    prefix = f"{setup}\n\n" if setup else ""
    return (
        f"{prefix}{asserts}\n\n\n"
        "def check(candidate):  # no-op: the asserts above already ran\n"
        "    pass\n"
    )


def load_mbpp(
    cache_dir: str | Path = "data/cache", limit: int | None = None, with_groups: bool = False
) -> list[Problem]:
    """Load (downloading + caching on first use) the 960 usable MBPP problems.

    Task ids are "Mbpp/<n>" so they never collide with "HumanEval/<n>".
    `with_groups=True` attaches the reference group from
    data/labels/mbpp_groups.json as each Problem's `tags`.
    """
    cache_path = Path(cache_dir) / "mbpp.jsonl"
    if not cache_path.exists():
        _download(cache_path)

    group_labels = load_mbpp_group_labels() if with_groups else {}

    problems: list[Problem] = []
    with cache_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if row["task_id"] in _FEW_SHOT_IDS or row["task_id"] in _EXCLUDED_IDS:
                continue
            task_id = f"Mbpp/{row['task_id']}"
            tests = [t.strip() for t in row["test_list"]]
            tags = [group_labels[task_id]] if task_id in group_labels else []
            problems.append(
                Problem(
                    task_id=task_id,
                    prompt=mbpp_prompt(row["text"], tests),
                    canonical_solution=row["code"],
                    test=mbpp_check(row.get("test_setup_code", ""), tests),
                    entry_point=_entry_point(row["code"], tests),
                    tags=tags,
                    benchmark="mbpp",
                )
            )
            if limit is not None and len(problems) >= limit:
                break
    return problems
