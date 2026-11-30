"""Score every benchmark problem's reference solution against its own test
oracle. All must pass; any failure means a broken problem or a harness bug.
CPU only. Run it on the cluster's Python, since scoring happens there:

    python scripts/check_benchmark_references.py --benchmark humaneval+mbpp
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor

from router.data.benchmarks import load_problems
from router.execution.scorer import score_candidate


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--benchmark", default="humaneval+mbpp")
    ap.add_argument("--cache-dir", default="data/cache")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    problems = load_problems(args.benchmark, cache_dir=args.cache_dir)

    def run(p):
        code = p.canonical_solution
        if p.task_id.startswith("HumanEval/"):
            code = p.prompt + code   # HumanEval's reference is only the function body
        return p, score_candidate(code, p)

    with ThreadPoolExecutor(args.workers) as ex:
        results = list(ex.map(run, problems))
    bad = [(p, s) for p, s in results if not s.passed]
    print(f"{len(problems) - len(bad)}/{len(problems)} reference solutions pass "
          f"({args.benchmark}, python {sys.version.split()[0]})")
    for p, s in bad:
        last = (s.sandbox.stderr.strip().splitlines() or ["<no stderr>"])[-1]
        print(f"  FAIL {p.task_id}: {s.reason}: {last[:160]}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
