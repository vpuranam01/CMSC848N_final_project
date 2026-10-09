"""Generate synthetic small/large model results for the local demo
(scripts/run_demo.sh) -- promoted from a one-off dev script into a real,
reusable CLI so the demo is reproducible from a fresh checkout.

Uses MockModelClient (no GPU, no model server) with a deliberately
NON-RANDOM responder: for each problem, it returns the canonical solution
with probability `correct_rate`, else a deliberate stub failure. This is
still i.i.d. per problem (no real correlation between problem content and
failure), so it demonstrates the PIPELINE MECHANICS end-to-end -- it is
NOT a substitute for real model generations. See MIDTERM_REPORT.md's
"Preliminary evidence" section for what IS real (the classifier results)
versus what this is (pipeline validation only).

Usage:
    python -m router.cli.generate_demo_data --limit 80 --output data/results/demo_baseline.jsonl
"""

from __future__ import annotations

import argparse
import datetime as dt
import random

from CMSC848N_final_project.src.router.config import ModelConfig
from CMSC848N_final_project.src.router.data import load_humaneval
from CMSC848N_final_project.src.router.execution import score_candidate
from CMSC848N_final_project.src.router.generation import build_prompt, extract_code
from CMSC848N_final_project.src.router.models.mock import MockModelClient
from CMSC848N_final_project.src.router.storage import RunRecord, append_record


def _make_responder(problems, correct_rate: float, rng: random.Random):
    def responder(prompt: str) -> str:
        for p in problems:
            if p.prompt in prompt:
                if rng.random() < correct_rate:
                    return f"```python\n{p.prompt}{p.canonical_solution}\n```"
                return "```python\n    raise NotImplementedError('demo stub')\n```"
        return "```python\n    pass\n```"

    return responder


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=80, help="Number of HumanEval problems to use.")
    parser.add_argument("--cache-dir", default="data/cache")
    parser.add_argument("--output", default="data/results/demo_baseline.jsonl")
    parser.add_argument("--small-correct-rate", type=float, default=0.45)
    parser.add_argument("--large-correct-rate", type=float, default=0.88)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    problems = load_humaneval(cache_dir=args.cache_dir, limit=args.limit, with_groups=True)
    print(f"Loaded {len(problems)} HumanEval problems.")

    # Fresh file each run -- this is demo/mock data, never append to it.
    open(args.output, "w").close()

    clients = {
        "small": (MockModelClient(
            ModelConfig(name="small", model_id="mock-small", backend="mock"),
            responder=_make_responder(problems, args.small_correct_rate, rng),
        ), "mock-small"),
        "large": (MockModelClient(
            ModelConfig(name="large", model_id="mock-large", backend="mock"),
            responder=_make_responder(problems, args.large_correct_rate, rng),
        ), "mock-large"),
    }

    for name, (client, model_id) in clients.items():
        n_pass = 0
        for problem in problems:
            prompt = build_prompt(problem)
            gen = client.generate(prompt)
            code = extract_code(gen.text)
            score = score_candidate(code, problem)
            n_pass += int(score.passed)
            record = RunRecord(
                task_id=problem.task_id,
                tags=problem.tags,
                model_name=name,
                model_id=model_id,
                prompt_text=prompt,
                raw_response=gen.text,
                extracted_code=code,
                passed=score.passed,
                score_reason=score.reason,
                latency_s=round(rng.uniform(0.5, 3.0) if name == "small" else rng.uniform(2.0, 6.0), 2),
                timestamp=dt.datetime.now(dt.timezone.utc).isoformat(),
            )
            append_record(args.output, record)
        print(f"{name}: {n_pass}/{len(problems)} passed (synthetic mock data, not a real result)")

    print(f"Wrote demo records to {args.output}")


if __name__ == "__main__":
    main()
