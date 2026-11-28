"""Re-score saved generations with the current test oracle, without calling
any model again. Use it after a fix to a benchmark's tests: the model's code
is stored in each record (`extracted_code`), so only scoring is redone.

Writes a new file by default (<name>.rescored.jsonl); --in-place replaces
the input after keeping a .bak copy. Records whose model call failed are
copied unchanged.

Usage:
    python -m router.cli.rescore_records --records data/results/mbpp_plus_t0.jsonl --benchmark mbpp_plus
    python -m router.cli.rescore_records --records data/results/mbpp_plus_t0.jsonl --benchmark mbpp_plus --in-place
"""

from __future__ import annotations

import argparse
import shutil
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

from router.data.benchmarks import BENCHMARKS, load_benchmark
from router.execution import score_candidate
from router.storage import append_record, read_records


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--records", type=Path, required=True)
    ap.add_argument("--benchmark", choices=BENCHMARKS, required=True)
    ap.add_argument("--cache-dir", type=Path, default=Path("data/cache"))
    ap.add_argument("--in-place", action="store_true", help="Replace --records (a .bak copy is kept).")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args(argv)

    problems = {p.task_id: p for p in load_benchmark(args.benchmark, cache_dir=args.cache_dir)}
    records = read_records(args.records)

    def rescore(r):
        if r.call_error or r.task_id not in problems:
            return r
        s = score_candidate(r.extracted_code, problems[r.task_id])
        return replace(r, passed=s.passed, score_reason=s.reason)

    with ThreadPoolExecutor(args.workers) as pool:
        new = list(pool.map(rescore, records))

    changes = Counter()
    for old, upd in zip(records, new):
        if old.passed != upd.passed:
            changes[(upd.model_name, "fail -> pass" if upd.passed else "pass -> fail")] += 1
            print(f"  {upd.task_id:12s} {upd.model_name:6s} {'fail -> pass' if upd.passed else 'pass -> fail'}")
    print(f"{len(records)} records re-scored; {sum(changes.values())} changed.")
    for (model, kind), n in sorted(changes.items()):
        print(f"  {model}: {n} {kind}")

    if args.in_place:
        backup = args.records.with_suffix(args.records.suffix + ".bak")
        shutil.copyfile(args.records, backup)
        out = args.records
        out.unlink()
        print(f"Kept the old file as {backup}")
    else:
        out = args.records.with_name(args.records.stem + ".rescored.jsonl")
        if out.exists():
            out.unlink()
    for r in new:
        append_record(out, r)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
