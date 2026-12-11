"""Numbers in README §3 for the Zaratan failure taxonomy (112 large-only
problems), computed from committed files only. CPU only, no model calls:

    python scripts/taxonomy_agreement.py

1. Problems per taxonomy group and category, and how many of each the
   example check catches (data/results/analysis_combined/example_checks.jsonl).
2. Agreement between the blind human spot check (30 problems, group level)
   and the LLM judge's group: raw agreement, Cohen's kappa, and the
   confusion counts.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

BENCHMARKS = ("humaneval", "mbpp_plus")


def check_key(task_id: str) -> str:
    """analyze_combined keys MBPP+ problems "MbppPlus/<n>" to keep them apart from original MBPP."""
    return task_id if task_id.startswith("HumanEval/") else "MbppPlus/" + task_id.split("/")[1]


def cohen_kappa(pairs: list[tuple[str, str]]) -> float:
    n = len(pairs)
    observed = sum(a == b for a, b in pairs) / n
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    expected = sum(ca[k] * cb[k] for k in ca.keys() | cb.keys()) / n ** 2
    return (observed - expected) / (1 - expected)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels-dir", type=Path, default=Path("data/labels/failure_taxonomy_zaratan"))
    ap.add_argument("--checks", type=Path, default=Path("data/results/analysis_combined/example_checks.jsonl"))
    args = ap.parse_args()

    labels = {}
    for b in BENCHMARKS:
        with open(args.labels_dir / b / "labels.csv", encoding="utf-8-sig", newline="") as f:
            labels.update({r["task_id"]: r for r in csv.DictReader(f)})
    flagged = {}
    for line in open(args.checks, encoding="utf-8"):
        r = json.loads(line)
        flagged[r["key"]] = r["flagged"]

    # 1. groups and categories, and the example check's catch rate on each
    totals, caught = Counter(), Counter()
    for t, r in labels.items():
        hit = flagged[check_key(t)]
        for k in (("group", r["llm_parent"]), ("category", r["llm_category"])):
            totals[k] += 1
            caught[k] += hit
    print(f"{len(labels)} large-only problems; the example check catches "
          f"{sum(flagged[check_key(t)] for t in labels)}")
    for kind in ("group", "category"):
        print(f"\n  {kind:40s} {'problems':>8s} {'caught':>7s}")
        for (k, name), n in sorted(totals.items(), key=lambda kv: -kv[1]):
            if k == kind:
                print(f"  {name:40s} {n:8d} {caught[(k, name)]:7d}")

    # 2. blind human spot check vs the LLM judge, at the group level
    with open(args.labels_dir / "spot_check" / "spot_check.csv", encoding="utf-8-sig", newline="") as f:
        sheet = [r for r in csv.DictReader(f) if r["human_category"].strip()]
    pairs = [(labels[r["task_id"]]["llm_parent"], r["human_category"].strip()) for r in sheet]
    agree = sum(a == b for a, b in pairs)
    print(f"\nSpot check: {len(pairs)} problems, human and LLM agree on {agree} "
          f"({agree / len(pairs):.0%}), Cohen's kappa {cohen_kappa(pairs):.2f}")
    for (llm, human), n in sorted(Counter(pairs).items(), key=lambda kv: -kv[1]):
        if llm != human:
            print(f"  LLM {llm:20s} human {human:20s} {n}")


if __name__ == "__main__":
    main()
