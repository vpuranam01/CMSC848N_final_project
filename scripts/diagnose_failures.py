"""Re-score the failed records in a results JSONL and show WHY each failed.

Records only keep a coarse `score_reason` ("runtime error"), so this reruns
each failed candidate through the same scorer and reports the exception type
(last stderr line). A harness bug shows up as one dominant non-assertion
error (NameError on the entry point, ImportError, SyntaxError in the test
code, ...); genuine wrong answers are mostly AssertionError.

Works on a partial file from a running job. Run on the cluster (scoring must
use the cluster's Python, see check_benchmark_references.py).

Usage:
  python scripts/diagnose_failures.py RESULTS.jsonl [--benchmark mbpp] [--show 5]
"""

from __future__ import annotations

import argparse
import collections
import json
import re

from router.data.benchmarks import load_problems
from router.execution.scorer import score_candidate


def _error_kind(stderr: str) -> str:
    lines = [l for l in stderr.strip().splitlines() if l.strip()]
    if not lines:
        return "<no stderr>"
    m = re.match(r"^(\w+(?:\.\w+)*(?:Error|Exception|Exit|Interrupt))\b", lines[-1])
    return m.group(1) if m else lines[-1][:60]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("records")
    ap.add_argument("--benchmark", default="humaneval+mbpp")
    ap.add_argument("--cache-dir", default="data/cache")
    ap.add_argument("--show", type=int, default=3, help="examples to print per error kind")
    args = ap.parse_args()

    problems = {p.task_id: p for p in load_problems(args.benchmark, cache_dir=args.cache_dir)}
    rows = [json.loads(l) for l in open(args.records) if l.strip()]
    failed = [r for r in rows if not r["passed"]]
    print(f"{args.records}: {len(rows)} records, {len(rows) - len(failed)} passed, {len(failed)} failed")

    kinds: collections.Counter[str] = collections.Counter()
    examples: dict[str, list[str]] = collections.defaultdict(list)
    for r in failed:
        if r.get("call_error"):
            kind, detail = "call_error", str(r["call_error"])[:150]
        elif not r["extracted_code"].strip():
            kind, detail = "empty candidate", r["raw_response"][:150].replace("\n", "\\n")
        else:
            res = score_candidate(r["extracted_code"], problems[r["task_id"]])
            if res.passed:
                kind, detail = "PASSES NOW", "recorded as failed but passes on rescore"
            elif res.reason == "timeout":
                kind, detail = "timeout", ""
            else:
                kind = _error_kind(res.sandbox.stderr)
                # drop the ^^^/~~~ marker lines Python 3.11+ adds to tracebacks
                lines = [l.strip() for l in res.sandbox.stderr.splitlines()
                         if l.strip() and not re.fullmatch(r"[\s^~]+", l)]
                detail = " | ".join(lines[-2:])[:200]
        kinds[kind] += 1
        if len(examples[kind]) < args.show:
            examples[kind].append(f"{r['model_name']} {r['task_id']}: {detail}")

    for kind, n in kinds.most_common():
        print(f"\n{n:4d}  {kind}")
        for e in examples[kind]:
            print(f"        {e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
