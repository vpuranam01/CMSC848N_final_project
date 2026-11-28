"""One entry point for loading any supported benchmark by name."""

from __future__ import annotations

from pathlib import Path

from router.data.humaneval import load_humaneval
from router.data.mbpp_plus import load_mbpp_plus
from router.data.types import Problem

BENCHMARKS = ("humaneval", "mbpp_plus")


def load_benchmark(
    name: str, cache_dir: str | Path = "data/cache", limit: int | None = None, with_groups: bool = False
) -> list[Problem]:
    if name == "humaneval":
        return load_humaneval(cache_dir=cache_dir, limit=limit, with_groups=with_groups)
    if name == "mbpp_plus":
        return load_mbpp_plus(cache_dir=cache_dir, limit=limit)
    raise ValueError(f"Unknown benchmark {name!r}; expected one of {BENCHMARKS}")
