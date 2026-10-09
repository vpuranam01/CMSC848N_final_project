"""Loader for DeepMind's CodeContests dataset, used ONLY as a source of
(problem text, topic tags) pairs to train/evaluate the task-group
classifier (proposal Step 1). It is not run through the HumanEval-style
execution harness -- CodeContests problems are stdin/stdout competitive
programming tasks, a different test format from HumanEval's
`check(candidate)` functions.

We only pull the `test` and `valid` splits (165 + 117 rows, ~115MB) rather
than the full 39-shard train split (~7-8GB) to keep this dev machine's
footprint small. The loader/URLs below generalize directly to pulling more
train shards later (e.g. on Zaratan, which has more scratch space) for a
more robustly-trained final classifier.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import requests

from CMSC848N_final_project.src.router.data.groups import assign_group, merge_rare_groups

_BASE_URL = "https://huggingface.co/datasets/deepmind/code_contests/resolve/main/data"
_SPLIT_FILES = {
    "test": "test-00000-of-00001-9c49eeff30aacaa8.parquet",
    "valid": "valid-00000-of-00001-5e672c5751f060d3.parquet",
}
_COLUMNS = ["name", "description", "cf_tags", "cf_rating", "source"]


@dataclass
class TaggedExample:
    text: str
    raw_tags: list[str]
    group: str


def _download_split(split: str, cache_dir: Path) -> Path:
    cache_path = cache_dir / f"code_contests_{split}.parquet"
    if cache_path.exists():
        return cache_path
    cache_dir.mkdir(parents=True, exist_ok=True)
    url = f"{_BASE_URL}/{_SPLIT_FILES[split]}"
    resp = requests.get(url, timeout=60)
    resp.raise_for_status()
    cache_path.write_bytes(resp.content)
    return cache_path


def load_code_contests_groups(
    cache_dir: str | Path = "data/raw",
    splits: tuple[str, ...] = ("test", "valid"),
    min_group_count: int = 10,
) -> list[TaggedExample]:
    """Load CodeContests problems as (text, group) pairs for the classifier.

    `min_group_count` relabels any group with fewer examples than this as
    "other" (see `groups.merge_rare_groups`).
    """
    cache_dir = Path(cache_dir)
    frames = []
    for split in splits:
        path = _download_split(split, cache_dir)
        frames.append(pd.read_parquet(path, columns=_COLUMNS))
    df = pd.concat(frames, ignore_index=True)

    raw_tags = [list(t) for t in df["cf_tags"]]
    groups = merge_rare_groups(
        [assign_group(t) for t in raw_tags], min_count=min_group_count
    )

    examples = [
        TaggedExample(text=row.description, raw_tags=tags, group=group)
        for row, tags, group in zip(df.itertuples(), raw_tags, groups)
    ]
    return examples
