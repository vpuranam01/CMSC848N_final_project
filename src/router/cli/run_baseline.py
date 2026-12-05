"""Run the small/large models over a benchmark and record pass/fail labels.

This is the Step 1-2 pipeline from the proposal's Future Plan: generate a
candidate for every problem with every configured model, score it against
the test oracle in the sandbox, and append one RunRecord per (problem,
model, sample) to the output JSONL file.

With samples_per_problem > 1 (or --samples N), each problem is generated N
times per model; each record's `extra` holds its sample_idx and temperature,
and `cli.compute_soft_labels` turns the samples into per-model pass rates.
An interrupted run resumes where it stopped (skip with --no-resume).

Usage:
    python -m router.cli.run_baseline --config configs/smoke_test.yaml
    python -m router.cli.run_baseline --config configs/models.example.yaml --limit 10
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from collections import defaultdict

from router.config import RunConfig, load_run_config
from router.data.benchmarks import load_benchmark
from router.execution import score_candidate
from router.generation import build_prompt, extract_code_for
from router.models import build_client
from router.storage import RunRecord, append_record, read_records


def _completed_samples(cfg: RunConfig) -> set[tuple[str, str, str, int]]:
    """(task_id, model_name, model_id, sample_idx) already in the output file
    with a real outcome, so an interrupted multi-sample run can pick up where
    it stopped. Samples whose model call failed are not counted as done, so
    they are retried. Records without a sample_idx (written before
    multi-sampling existed) are ignored."""
    done = set()
    n_legacy = 0
    for r in read_records(cfg.output_path):
        idx = r.extra.get("sample_idx") if isinstance(r.extra, dict) else None
        if idx is None:
            n_legacy += 1
        elif not r.call_error:
            done.add((r.task_id, r.model_name, r.model_id, int(idx)))
    if n_legacy:
        print(
            f"WARNING: {cfg.output_path} has {n_legacy} records without a sample_idx "
            f"(older runs). They are not resumed and will be mixed with new samples; "
            f"use a fresh output file for multi-sample runs."
        )
    return done


def run(cfg: RunConfig, resume: bool = True) -> bool:
    """Returns False if the call-error rate was high enough that the run
    likely didn't actually exercise the model (e.g. the server never came
    up) -- main() uses this to exit non-zero so a broken Zaratan job fails
    loudly in Slurm's exit code rather than silently writing a baseline.jsonl
    that LOOKS complete but is actually full of "model_call_failed" rows."""
    problems = load_benchmark(cfg.benchmark, cache_dir=cfg.cache_dir, limit=cfg.limit)
    print(f"Loaded {len(problems)} problems from {cfg.benchmark}.")

    done = _completed_samples(cfg) if resume else set()
    if done:
        print(f"Resuming: {len(done)} samples already in {cfg.output_path} will be skipped.")

    pass_counts: dict[str, int] = defaultdict(int)
    call_error_counts: dict[str, int] = defaultdict(int)
    total_counts: dict[str, int] = defaultdict(int)

    for model_cfg in cfg.models:
        client = build_client(model_cfg)
        print(f"\n== Model: {model_cfg.name} ({model_cfg.model_id}, backend={model_cfg.backend}) ==")

        for problem in problems:
            prompt = build_prompt(problem)
            for sample_idx in range(cfg.samples_per_problem):
                if (problem.task_id, model_cfg.name, model_cfg.model_id, sample_idx) in done:
                    continue
                gen = client.generate(prompt)
                extracted = extract_code_for(problem, gen.text) if gen.ok else ""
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
                    extra={
                        "sample_idx": sample_idx,
                        "samples_per_problem": cfg.samples_per_problem,
                        "temperature": model_cfg.temperature,
                    },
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
                sample = f" [sample {sample_idx + 1}/{cfg.samples_per_problem}]" if cfg.samples_per_problem > 1 else ""
                print(f"  {problem.task_id}{sample}: {status} ({record.score_reason})")

    print("\n== Summary (this invocation only) ==")
    ok = True
    if not total_counts:
        print("Nothing to do: every sample was already in the output file.")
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
    parser.add_argument("--benchmark", default=None, help="Override the config's benchmark (humaneval, mbpp, humaneval+mbpp).")
    parser.add_argument(
        "--samples", type=int, default=None,
        help="Override samples_per_problem (generations per problem per model).",
    )
    parser.add_argument(
        "--no-resume", action="store_true",
        help="Generate every sample even if the output file already has it.",
    )
    args = parser.parse_args()

    cfg = load_run_config(args.config)
    if args.limit is not None:
        cfg.limit = args.limit
    if args.benchmark is not None:
        cfg.benchmark = args.benchmark
    if args.samples is not None:
        cfg.samples_per_problem = args.samples
    if args.output is not None:
        from pathlib import Path

        cfg.output_path = Path(args.output)

    ok = run(cfg, resume=not args.no_resume)
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
