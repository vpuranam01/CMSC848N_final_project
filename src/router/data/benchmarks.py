"""One entry point for every CLI that needs the problem set.

`benchmark` is "humaneval", "mbpp", "mbpp_plus", "apps", or several joined with "+"
(e.g. "humaneval+mbpp"); problems are concatenated in that order. Task ids
are prefixed per benchmark ("HumanEval/…", "Mbpp/…"), so pooled sets never
collide, and records from separate per-benchmark runs can be concatenated.

`limit` caps the TOTAL number of problems (smoke tests), taking them in order.
"""

from __future__ import annotations

from pathlib import Path

from router.data.apps import load_apps
from router.data.humaneval import load_humaneval
from router.data.mbpp import load_mbpp
from router.data.mbpp_plus import load_mbpp_plus
from router.data.types import Problem

_LOADERS = {"humaneval": load_humaneval, "mbpp": load_mbpp, "mbpp_plus": load_mbpp_plus, "apps": load_apps}
BENCHMARKS = tuple(_LOADERS)


def parse_benchmark(benchmark: str) -> list[str]:
    parts = [b.strip().lower() for b in benchmark.split("+") if b.strip()]
    unknown = [b for b in parts if b not in _LOADERS]
    if not parts or unknown:
        raise ValueError(
            f"Unsupported benchmark {benchmark!r}: use one of {', '.join(BENCHMARKS)} "
            f"or several joined with '+', e.g. 'humaneval+mbpp'"
        )
    if len(set(parts)) != len(parts):
        raise ValueError(f"benchmark {benchmark!r} lists the same benchmark twice")
    return parts


def load_problems(
    benchmark: str,
    cache_dir: str | Path = "data/cache",
    limit: int | None = None,
    with_groups: bool = False,
) -> list[Problem]:
    problems: list[Problem] = []
    for name in parse_benchmark(benchmark):
        remaining = None if limit is None else limit - len(problems)
        if remaining is not None and remaining <= 0:
            break
        problems.extend(_LOADERS[name](cache_dir=cache_dir, limit=remaining, with_groups=with_groups))
    return problems


def load_benchmark(
    name: str, cache_dir: str | Path = "data/cache", limit: int | None = None, with_groups: bool = False
) -> list[Problem]:
    """Same as `load_problems`; kept for the scripts that call it by this name."""
    return load_problems(name, cache_dir=cache_dir, limit=limit, with_groups=with_groups)
