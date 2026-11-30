"""Evaluate the docstring-example cascade on EXISTING generations (no new
model calls): for every small-model answer in the results file, run it on
the examples written in its problem's docstring; if any fails, the cascade
escalates that problem to the large model.

Reports:
  1. Coverage -- how many problems have usable (reference-validated) examples.
  2. Detection -- of the small model's real failures (hidden tests), how many
     the examples catch, and how many correct answers they flag wrongly.
  3. By outcome class -- consistent large-only vs both-pass problems etc.,
     and by failure-taxonomy category if labels.csv exists.
  4. Cascade vs baselines -- pass count and large-model share, per run:
     always-small, always-large, the example cascade, and the oracle.

Usage:
    python -m router.cli.eval_example_cascade
    python -m router.cli.eval_example_cascade --records data/results/local_full.jsonl
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from router.data.benchmarks import BENCHMARKS, load_benchmark
from router.evaluation.example_check import run_examples, validate_examples
from router.evaluation.soft_labels import Thresholds, compute_soft_labels
from router.storage.records import RunRecord, read_records


def _pct(a: int, b: int) -> str:
    return f"{a}/{b} ({a / b:.0%})" if b else f"{a}/0"


def _runs(records: list[RunRecord], model: str) -> dict[str, list[RunRecord]]:
    """{task_id: [records of `model`, oldest first]}, model-call failures excluded."""
    out: dict[str, list[RunRecord]] = defaultdict(list)
    for r in sorted(records, key=lambda r: r.timestamp):
        if r.model_name == model and not r.call_error:
            out[r.task_id].append(r)
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--records", type=Path, default=Path("data/results/local_full.jsonl"))
    ap.add_argument("--benchmark", choices=BENCHMARKS, default="humaneval")
    ap.add_argument("--cache-dir", type=Path, default=Path("data/cache"))
    ap.add_argument("--labels", type=Path, default=Path("data/labels/failure_taxonomy/labels.csv"),
                    help="Failure-taxonomy labels, for the per-category breakdown (optional).")
    ap.add_argument("--output", type=Path, default=None,
                    help="Per-answer results JSONL (default: data/results/example_check_<records stem>.jsonl)")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args(argv)

    problems = {p.task_id: p for p in load_benchmark(args.benchmark, cache_dir=args.cache_dir)}
    records = read_records(args.records)
    small_runs, large_runs = _runs(records, "small"), _runs(records, "large")
    tasks = sorted(set(small_runs) & set(large_runs) & set(problems), key=lambda t: int(t.rsplit("/", 1)[1]))

    # 1. Examples, validated against the reference solution.
    with ThreadPoolExecutor(args.workers) as pool:
        examples = dict(zip(tasks, pool.map(lambda t: validate_examples(problems[t]), tasks)))
    covered = [t for t in tasks if examples[t]]
    print(f"Problems: {len(tasks)}. With usable docstring examples: {_pct(len(covered), len(tasks))}; "
          f"{sum(len(v) for v in examples.values())} examples in total.")

    # 2. Run every small-model answer on its problem's examples.
    jobs = [(t, i, r) for t in tasks for i, r in enumerate(small_runs[t])]
    with ThreadPoolExecutor(args.workers) as pool:
        checks = list(pool.map(lambda j: run_examples(j[2].extracted_code, problems[j[0]], examples[j[0]]), jobs))
    flagged = {(t, i): c.flagged for (t, i, _), c in zip(jobs, checks)}

    out = args.output or Path("data/results") / f"example_check_{args.records.stem}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for (t, i, r), c in zip(jobs, checks):
            f.write(json.dumps({
                "task_id": t, "run": i, "small_passed_hidden_tests": r.passed,
                "n_examples": c.n_examples, "n_failed": c.n_failed, "crashed": c.crashed,
                "flagged": c.flagged, "detail": c.detail,
            }) + "\n")

    # 3. Detection quality over all small answers.
    fails = [(t, i) for t, i, r in jobs if not r.passed]
    passes = [(t, i) for t, i, r in jobs if r.passed]
    caught = sum(flagged[k] for k in fails)
    false_alarms = sum(flagged[k] for k in passes)
    print(f"\nSmall-model answers checked: {len(jobs)} ({len(fails)} fail the hidden tests, {len(passes)} pass)")
    print(f"  Real failures caught by the examples:    {_pct(caught, len(fails))}")
    fails_cov = [k for k in fails if examples[k[0]]]
    print(f"    ... among problems that HAVE examples:  {_pct(sum(flagged[k] for k in fails_cov), len(fails_cov))}")
    print(f"  Correct answers wrongly flagged:         {_pct(false_alarms, len(passes))}")
    n_flag = caught + false_alarms
    print(f"  Precision (flagged answers that really fail): {_pct(caught, n_flag)}")

    # By outcome class, using every run (low=0/high=1 = 'in every run').
    classes = {l.task_id: l.outcome for l in compute_soft_labels(records, Thresholds(0.0, 1.0))}
    print("\nShare of small answers flagged, by problem class (class uses all runs):")
    for cls in ("large_only", "both_pass", "both_fail", "small_only", "uncertain"):
        keys = [(t, i) for t, i, _ in jobs if classes.get(t) == cls]
        if keys:
            print(f"  {cls:12s} {_pct(sum(flagged[k] for k in keys), len(keys))}")

    if args.labels.exists():
        with args.labels.open(encoding="utf-8-sig", newline="") as f:
            labels = {r["task_id"]: r for r in csv.DictReader(f)}
        rows = [labels[t] for t in tasks if t in labels and labels[t].get("consistent_large_only") == "yes"]
        if rows:
            print(f"\nConsistent large-only problems caught (all runs flagged), by taxonomy category:")
            by_cat: dict[str, list[bool]] = defaultdict(list)
            for row in rows:
                t = row["task_id"]
                all_flagged = all(flagged[(t, i)] for i in range(len(small_runs[t])))
                by_cat[(row.get("llm_parent", ""), row["llm_category"])].append(all_flagged)
            for (parent, cat), vals in sorted(by_cat.items()):
                print(f"  {parent:20s} {cat:40s} {_pct(sum(vals), len(vals))}")
            total = [v for vals in by_cat.values() for v in vals]
            print(f"  {'':20s} {'TOTAL':40s} {_pct(sum(total), len(total))}")

    # 4. Cascade vs baselines, one routing decision per problem per run.
    n_runs = min(min(len(small_runs[t]), len(large_runs[t])) for t in tasks)
    print(f"\nRouting on {len(tasks)} problems ({n_runs} runs; pass counts are per run, then mean):")
    print(f"  {'policy':16s} {'passed':>16s} {'large share':>12s}")
    results: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for i in range(n_runs):
        s = {t: small_runs[t][i].passed for t in tasks}
        g = {t: large_runs[t][i].passed for t in tasks}
        esc = {t: flagged[(t, i)] for t in tasks}
        results["always_small"].append((sum(s.values()), 0))
        results["always_large"].append((sum(g.values()), len(tasks)))
        results["example_cascade"].append((sum(g[t] if esc[t] else s[t] for t in tasks), sum(esc.values())))
        oracle_esc = [t for t in tasks if not s[t] and g[t]]
        results["oracle"].append((sum(s[t] or g[t] for t in tasks), len(oracle_esc)))
    for name in ("always_small", "always_large", "example_cascade", "oracle"):
        runs = results[name]
        passed = " / ".join(str(p) for p, _ in runs)
        mean_p = sum(p for p, _ in runs) / len(runs)
        share = sum(e for _, e in runs) / (len(runs) * len(tasks))
        print(f"  {name:16s} {passed + f' (mean {mean_p:.1f})':>16s} {share:12.1%}")

    print(f"\nPer-answer results written to {out}")


if __name__ == "__main__":
    main()
