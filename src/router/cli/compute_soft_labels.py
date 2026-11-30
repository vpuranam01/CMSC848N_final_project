"""Turn a multi-sample run (from `cli.run_baseline` with samples_per_problem
> 1) into soft pass@1 labels: per problem, each model's pass rate over its
samples, a 95% interval, and an outcome bucket (large_only, both_pass, ...;
see `evaluation.soft_labels`).

Writes a CSV with one row per problem and prints a summary, including how
the reliable large-only set compares with a single-run baseline file.

Usage:
    python -m router.cli.compute_soft_labels --records data/results/humaneval_k10.jsonl
    python -m router.cli.compute_soft_labels --records data/results/humaneval_k10.jsonl \
        --compare data/results/local_full.jsonl --low 0.2 --high 0.8
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import Counter
from pathlib import Path

from router.evaluation.soft_labels import Thresholds, compute_soft_labels, wilson_interval
from router.storage.records import RunRecord, read_records


def _task_sort_key(task_id: str):
    m = re.search(r"(\d+)$", task_id)
    return (task_id.rsplit("/", 1)[0], int(m.group(1)) if m else 0)


def _single_run_large_only(records: list[RunRecord]) -> set[str]:
    """The old definition: latest run per (task, model), small failed and large passed."""
    latest: dict[tuple[str, str], RunRecord] = {}
    for r in records:
        if r.call_error:
            continue
        key = (r.task_id, r.model_name)
        if key not in latest or r.timestamp > latest[key].timestamp:
            latest[key] = r
    tasks = {t for t, _ in latest}
    return {
        t for t in tasks
        if (t, "small") in latest and (t, "large") in latest
        and latest[(t, "large")].passed and not latest[(t, "small")].passed
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--records", type=Path, required=True, help="Multi-sample RunRecord JSONL.")
    ap.add_argument("--output", type=Path, default=None,
                    help="CSV path (default: data/labels/soft_labels_<records stem>.csv)")
    ap.add_argument("--low", type=float, default=0.2, help="'rarely passes' if pass rate <= low")
    ap.add_argument("--high", type=float, default=0.8, help="'usually passes' if pass rate >= high")
    ap.add_argument("--compare", type=Path, default=None,
                    help="Single-run baseline JSONL to compare the large-only set against.")
    args = ap.parse_args(argv)

    records = read_records(args.records)
    if not records:
        sys.exit(f"No records in {args.records}.")
    labels = sorted(
        compute_soft_labels(records, Thresholds(args.low, args.high)),
        key=lambda l: _task_sort_key(l.task_id),
    )
    if not labels:
        sys.exit("No problem has samples from both the small and the large model.")

    out = args.output or Path("data/labels") / f"soft_labels_{args.records.stem}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "task_id", "outcome",
            "small_pass_rate", "small_k", "small_n", "small_ci_low", "small_ci_high",
            "large_pass_rate", "large_k", "large_n", "large_ci_low", "large_ci_high",
            "small_call_errors", "large_call_errors",
        ])
        for l in labels:
            s_lo, s_hi = wilson_interval(l.small.k, l.small.n)
            g_lo, g_hi = wilson_interval(l.large.k, l.large.n)
            w.writerow([
                l.task_id, l.outcome,
                f"{l.small.pass_rate:.3f}", l.small.k, l.small.n, f"{s_lo:.3f}", f"{s_hi:.3f}",
                f"{l.large.pass_rate:.3f}", l.large.k, l.large.n, f"{g_lo:.3f}", f"{g_hi:.3f}",
                l.small.n_call_errors, l.large.n_call_errors,
            ])

    n_samples = Counter((l.small.n, l.large.n) for l in labels)
    print(f"{len(labels)} problems. Samples per problem (small, large): "
          + ", ".join(f"{s}/{g} x{c}" for (s, g), c in n_samples.most_common()))
    expected = max(max(l.small.n, l.large.n) for l in labels)
    short = [l.task_id for l in labels if min(l.small.n, l.large.n) < expected]
    if short:
        print(f"  WARNING: {len(short)} problems have fewer samples than the rest "
              f"(interrupted run or call errors?) -- e.g. {short[:5]}")

    mean_small = sum(l.small.pass_rate for l in labels) / len(labels)
    mean_large = sum(l.large.pass_rate for l in labels) / len(labels)
    print(f"Mean pass@1: small {mean_small:.3f}, large {mean_large:.3f}")

    print(f"\nOutcome buckets (low <= {args.low}, high >= {args.high}):")
    for name in ("large_only", "both_pass", "both_fail", "small_only", "uncertain"):
        print(f"  {name:12s} {sum(l.outcome == name for l in labels):4d}")

    large_only = {l.task_id for l in labels if l.outcome == "large_only"}
    print(f"\nLarge-only problems ({len(large_only)}): "
          + ", ".join(sorted(large_only, key=_task_sort_key)))

    if args.compare:
        old = _single_run_large_only(read_records(args.compare))
        by_id = {l.task_id: l for l in labels}
        print(f"\nVs single-run large-only set in {args.compare} ({len(old)} problems):")
        print(f"  still large-only:           {len(old & large_only)}")
        print(f"  no longer large-only:       {len(old - large_only)}")
        for t in sorted(old - large_only, key=_task_sort_key):
            l = by_id.get(t)
            if l:
                print(f"    {t:15s} {l.outcome:10s} small {l.small.k}/{l.small.n}, large {l.large.k}/{l.large.n}")
        print(f"  newly large-only:           {len(large_only - old)}")

    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
