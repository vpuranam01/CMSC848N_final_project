"""Loader for the official HumanEval benchmark (164 problems).

HumanEval has no topic tags from the benchmark itself -- that's why
data/labels/humaneval_groups.json exists: a one-rater LLM-assigned
reference group label per problem (see that file's "_meta" for the
disclosed methodology/limitations), used as an independent out-of-domain
test set for the GroupClassifier trained on CodeContests. These are NOT
official benchmark tags; pass `with_groups=True` to attach them, and treat
anything derived from them accordingly.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import requests

from CMSC848N_final_project.src.router.data.types import Problem

_SOURCE_URL = (
    "https://raw.githubusercontent.com/openai/human-eval/master/data/HumanEval.jsonl.gz"
)
_GROUP_LABELS_PATH = Path(__file__).resolve().parents[3] / "data" / "labels" / "humaneval_groups.json"


def _download(cache_path: Path) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    resp = requests.get(_SOURCE_URL, timeout=30)
    resp.raise_for_status()
    cache_path.write_bytes(resp.content)


def load_humaneval_group_labels(path: str | Path | None = None) -> dict[str, str]:
    """Load the {task_id: group} dict from data/labels/humaneval_groups.json.
    Returns {} if the file isn't present (these labels are optional)."""
    p = Path(path) if path is not None else _GROUP_LABELS_PATH
    if not p.exists():
        return {}
    return json.loads(p.read_text())["labels"]


def load_humaneval(
    cache_dir: str | Path = "data/raw", limit: int | None = None, with_groups: bool = False
) -> list[Problem]:
    """Load (downloading + caching on first use) all HumanEval problems.

    `with_groups=True` attaches the LLM-assigned reference labels from
    `load_humaneval_group_labels` as each Problem's `tags` (as a single-
    element list, e.g. `["dynamic_programming"]`) -- see that function's
    and the label file's `_meta` for the single-rater-LLM labeling
    methodology before treating these as a verified ground truth.
    """
    cache_path = Path(cache_dir) / "HumanEval.jsonl.gz"
    if not cache_path.exists():
        _download(cache_path)

    group_labels = load_humaneval_group_labels() if with_groups else {}

    problems: list[Problem] = []
    with gzip.open(cache_path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            task_id = row["task_id"]
            tags = [group_labels[task_id]] if task_id in group_labels else []
            problems.append(
                Problem(
                    task_id=task_id,
                    prompt=row["prompt"],
                    canonical_solution=row["canonical_solution"],
                    test=row["test"],
                    entry_point=row["entry_point"],
                    tags=tags,
                )
            )
            if limit is not None and len(problems) >= limit:
                break
    return problems
