"""Run the small/large models over a benchmark and record pass/fail labels.

This is the Step 1-2 pipeline from the proposal's Future Plan: generate a
candidate for every problem with every configured model, score it against
the test oracle in the sandbox, and append one RunRecord per (problem,
model) to the output JSONL file.

Usage:
    python -m router.cli.run_baseline --config configs/smoke_test.yaml
    python -m router.cli.run_baseline --config configs/models.example.yaml --limit 10
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from collections import defaultdict

from CMSC848N_final_project.src.router.config import RunConfig, load_run_config
from CMSC848N_final_project.src.router.data import load_humaneval
from CMSC848N_final_project.src.router.execution import score_candidate
from CMSC848N_final_project.src.router.generation import build_prompt, extract_code
from CMSC848N_final_project.src.router.models import build_client
from CMSC848N_final_project.src.router.storage import RunRecord, append_record


def run(cfg: RunConfig) -> bool:
    """Returns False if the call-error rate was high enough that the run
    likely didn't actually exercise the model (e.g. the server never came
    up) -- main() uses this to exit non-zero so a broken Zaratan job fails
    loudly in Slurm's exit code rather than silently writing a baseline.jsonl
    that LOOKS complete but is actually full of "model_call_failed" rows."""
    if cfg.benchmark != "humaneval":
        raise ValueError(f"Unsupported benchmark: {cfg.benchmark!r} (only 'humaneval' so far)")

    problems = load_humaneval(cache_dir=cfg.cache_dir, limit=cfg.limit)
    print(f"Loaded {len(problems)} problems from {cfg.benchmark}.")

    pass_counts: dict[str, int] = defaultdict(int)
    call_error_counts: dict[str, int] = defaultdict(int)
    total_counts: dict[str, int] = defaultdict(int)

    for model_cfg in cfg.models:
        client = build_client(model_cfg)
        print(f"\n== Model: {model_cfg.name} ({model_cfg.model_id}, backend={model_cfg.backend}) ==")

        for problem in problems:
            for _ in range(cfg.samples_per_problem):
                prompt = build_prompt(problem)
                gen = client.generate(prompt)
                extracted = extract_code(gen.text) if gen.ok else ""
                score = (
                    score_candidate(extracted, problem)
                    if gen.ok
                    else None
                )

                record = RunRecord(
                    task_id=problem.task_id,
                    tags=problem.tags,
                    model_name=model_cfg.name,
                    model_id=model_cfg.model_id,
                    prompt_text=prompt,
                    raw_response=gen.text,
                    extracted_code=extracted,
                    passed=bool(score and score.passed),
                    score_reason=score.reason if score else "model_call_failed",
                    latency_s=gen.latency_s,
                    timestamp=dt.datetime.now(dt.timezone.utc).isoformat(),
                    prompt_tokens=gen.prompt_tokens,
                    completion_tokens=gen.completion_tokens,
                    call_error=gen.error,
                )
                append_record(cfg.output_path, record)

                total_counts[model_cfg.name] += 1
                if record.passed:
                    pass_counts[model_cfg.name] += 1
                if record.call_error:
                    call_error_counts[model_cfg.name] += 1

                status = "PASS" if record.passed else "FAIL"
                if record.call_error:
                    status += " (MODEL CALL FAILED, not a real coding outcome)"
                print(f"  {problem.task_id}: {status} ({record.score_reason})")

    print("\n== Summary ==")
    ok = True
    for name in total_counts:
        n = total_counts[name]
        p = pass_counts[name]
        errs = call_error_counts[name]
        print(f"{name}: {p}/{n} passed ({p / n:.1%}), {errs} model-call failures ({errs / n:.1%})")
        if errs / n > 0.2:
            print(
                f"  WARNING: >20% of {name}'s calls failed at the API level (timeout/connection "
                f"error) -- check the server before trusting this data; these do NOT count as "
                f"coding failures and build_eval_items excludes them by default."
            )
            ok = False
    print(f"Records written to {cfg.output_path}")
    return ok


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Path to a RunConfig YAML file.")
    parser.add_argument("--limit", type=int, default=None, help="Override problem count cap.")
    parser.add_argument("--output", default=None, help="Override output JSONL path.")
    args = parser.parse_args()

    cfg = load_run_config(args.config)
    if args.limit is not None:
        cfg.limit = args.limit
    if args.output is not None:
        from pathlib import Path

        cfg.output_path = Path(args.output)

    ok = run(cfg)
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
