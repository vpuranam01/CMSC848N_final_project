"""Build data/cache/apps/apps_prepared.jsonl from the raw APPS files (run once).

Input: data/cache/apps/test.jsonl (and train.jsonl with --splits test,train),
from huggingface.co/datasets/codeparrot/apps.

For every problem that passes the cheap filters (router.data.apps.candidates:
introductory/interview, stdin/stdout, at least --min-tests hidden tests, has
reference solutions), this runs up to 5 of its reference solutions on its
hidden tests in the sandbox and keeps the first that passes them all; a
problem with no passing reference is dropped (its tests or references are
broken, so its labels could not be trusted). It then parses the statement's
sample input/output pairs and keeps those the reference passes.

Progress is saved to apps_prepared.partial.jsonl after every problem, so an
interrupted run resumes where it stopped. A report (counts per difficulty,
why problems were dropped, how many have samples, how often a sample is
also one of the hidden tests) goes to apps_prepared_report.json.

Usage:
    PYTHONPATH=src python -m router.cli.prepare_apps [--workers 8] [--limit 50]
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from router.data.apps import MAX_TEST_CHARS, MAX_TESTS, MIN_TESTS, PREPARED, candidates, to_problem
from router.evaluation.example_check import extract_examples, validate_examples
from router.execution.stdio import run_io_tests


def validate_one(row: dict) -> dict:
    """The row with "solution" and sample stats filled in, or "rejected"."""
    for k, sol in enumerate(row["solutions"]):
        res = run_io_tests(sol, row["inputs"], row["outputs"])
        if res.passed:
            break
    else:
        return {"task_id": row["task_id"], "difficulty": row["difficulty"], "rejected": "no passing reference"}
    out = {k_: v for k_, v in row.items() if k_ != "solutions"}
    out["solution"] = sol
    out["reference_index"] = k
    p = to_problem(out)
    found = extract_examples(p)
    kept = validate_examples(p, found)
    hidden = {i.strip() for i in row["inputs"]}
    out["n_samples_parsed"] = len(found)
    out["n_examples"] = len(kept)
    out["n_examples_in_tests"] = sum(e.expr.strip() in hidden for e in kept)
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cache-dir", default="data/cache")
    ap.add_argument("--splits", default="test", help="comma-separated: test, train")
    ap.add_argument("--min-tests", type=int, default=MIN_TESTS)
    ap.add_argument("--max-tests", type=int, default=MAX_TESTS)
    ap.add_argument("--max-test-chars", type=int, default=MAX_TEST_CHARS)
    ap.add_argument("--limit", type=int, default=None, help="only the first N candidates (smoke test)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args(argv)

    raw = Path(args.cache_dir) / "apps"
    rows, dropped = candidates(raw, tuple(args.splits.split(",")), min_tests=args.min_tests,
                               max_tests=args.max_tests, max_test_chars=args.max_test_chars)
    if args.limit:
        rows = rows[: args.limit]
    print(f"{len(rows)} candidates after filters; dropped before validation: {dropped}")

    partial = raw / PREPARED.replace(".jsonl", ".partial.jsonl")
    done = {}
    if partial.exists():
        for line in open(partial, encoding="utf-8"):
            r = json.loads(line)
            done[r["task_id"]] = r
    todo = [r for r in rows if r["task_id"] not in done]
    print(f"validating {len(todo)} references with {args.workers} workers ({len(done)} done earlier)")

    with ThreadPoolExecutor(args.workers) as pool, open(partial, "a", encoding="utf-8") as f:
        futures = [pool.submit(validate_one, r) for r in todo]
        for n, fut in enumerate(as_completed(futures), 1):
            r = fut.result()
            done[r["task_id"]] = r
            f.write(json.dumps(r) + "\n")
            f.flush()
            if n % 50 == 0 or n == len(todo):
                kept = sum("rejected" not in d for d in done.values())
                print(f"  {n}/{len(todo)} validated; {kept} kept so far", flush=True)

    order = [r["task_id"] for r in rows]
    final = [done[t] for t in order if t in done and "rejected" not in done[t]]
    rejected = [done[t] for t in order if t in done and "rejected" in done[t]]
    with open(raw / PREPARED, "w", encoding="utf-8") as f:
        for r in final:
            f.write(json.dumps(r) + "\n")

    with_ex = [r for r in final if r["n_examples"] > 0]
    n_ex = sum(r["n_examples"] for r in final)
    report = {
        "splits": args.splits, "min_tests": args.min_tests, "max_tests": args.max_tests,
        "max_test_chars": args.max_test_chars,
        "dropped_before_validation": dropped,
        "candidates": len(rows),
        "rejected_no_passing_reference": len(rejected),
        "kept": len(final),
        "kept_by_difficulty": dict(Counter(r["difficulty"] for r in final)),
        "kept_by_split": dict(Counter(r["split"] for r in final)),
        "with_examples": len(with_ex),
        "examples_total": n_ex,
        "examples_also_hidden_tests": sum(r["n_examples_in_tests"] for r in final),
        "problems_all_examples_in_tests": sum(r["n_examples"] > 0 and r["n_examples_in_tests"] == r["n_examples"]
                                               for r in final),
        "hidden_tests_mean": sum(len(r["inputs"]) for r in final) / max(1, len(final)),
    }
    (raw / PREPARED.replace(".jsonl", "_report.json")).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print(f"wrote {raw / PREPARED}")


if __name__ == "__main__":
    main()
