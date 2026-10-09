"""Maps raw Codeforces topic tags (from CodeContests' `cf_tags`) onto the
proposal's coarse task groups: arrays/strings, dynamic programming,
graphs/trees, math/greedy, with an `other` catch-all.

A problem usually carries several raw tags; we need exactly one group per
problem for calibration (each group gets its own threshold), so ties are
broken by PRIORITY -- the first group in that list with any matching raw
tag wins. Order reflects which categories the proposal calls out as
distinct failure modes worth isolating (e.g. "struggles with dynamic
programming" is a specific, useful signal -- co-occurring math/greedy tags
shouldn't swallow it).
"""

from __future__ import annotations

from collections import Counter

GROUP_TAG_MAP: dict[str, set[str]] = {
    "dynamic_programming": {"dp"},
    "graphs_trees": {
        "graphs", "trees", "dfs and similar", "shortest paths",
        "graph matchings", "dsu", "flows",
    },
    "math_greedy": {
        "math", "greedy", "number theory", "combinatorics", "probabilities",
        "geometry", "bitmasks", "fft", "matrices", "ternary search",
        "binary search", "meet-in-the-middle", "games",
    },
    "arrays_strings": {
        "strings", "sortings", "data structures", "implementation",
        "two pointers", "string suffix structures", "hashing",
        "divide and conquer",
    },
}

PRIORITY: list[str] = [
    "dynamic_programming", "graphs_trees", "math_greedy", "arrays_strings",
]

OTHER = "other"

ALL_GROUPS: list[str] = [*PRIORITY, OTHER]


def assign_group(tags: list[str]) -> str:
    """Pick one coarse group for a problem given its raw benchmark tags.

    If a tag is already one of the 5 canonical group names (e.g. a
    benchmark that was pre-labeled directly in this taxonomy, like the
    manually/LLM-assigned HumanEval labels in data/raw/humaneval_groups.json),
    it's returned as-is rather than looked up in GROUP_TAG_MAP, which only
    knows about raw benchmark-specific tags (e.g. Codeforces' "dp", "graphs").
    """
    for tag in tags:
        if tag in ALL_GROUPS:
            return tag
    tagset = set(tags)
    for group in PRIORITY:
        if tagset & GROUP_TAG_MAP[group]:
            return group
    return OTHER


def merge_rare_groups(
    groups: list[str], min_count: int = 10, fallback: str = OTHER
) -> list[str]:
    """Relabel groups with fewer than `min_count` examples as `fallback`
    (per the proposal: "Categories with too few examples may need to be
    combined"). `fallback` itself is never relabeled.
    """
    counts = Counter(groups)
    return [
        g if g == fallback or counts[g] >= min_count else fallback
        for g in groups
    ]
