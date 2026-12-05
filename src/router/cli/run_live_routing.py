"""Live routing experiment (proposal Step 4 under real traffic): replay the
low/normal/bursty arrival patterns in wall-clock time against the small
and large models served CONCURRENTLY (scripts/zaratan/serve_both_models.slurm),
routing every request with each policy, then score and report the same
metrics as cli.run_experiment -- plus measured GPU utilization and vLLM's
own queue gauges.

Uses the same TEST partition as cli.run_experiment (same records file,
fractions and seed), verified against the split recorded in
--thresholds, so live and simulated numbers cover the same problems.

Cost: every (pattern, policy) pair is a real --duration-s run plus drain
time, so the default 3 patterns x 4 policies x 300 s is ~1 h+ of GPU time.
Narrow with --patterns / --policies for a pilot.

Usage (inside the 2-GPU job, both servers already up):
    python -m router.cli.run_live_routing \\
        --config configs/zaratan_live.yaml \\
        --records data/results/zaratan_baseline.jsonl \\
        --group-classifier data/cache/group_classifier.joblib \\
        --risk-predictor data/cache/risk_predictor.joblib \\
        --thresholds data/cache/thresholds.json \\
        --use-server-priority
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import requests

from router.classification.group_classifier import GroupClassifier
from router.config import load_run_config
from router.data.groups import ALL_GROUPS
from router.data.benchmarks import load_problems
from router.evaluation.baselines import align_to_arrivals, build_baselines
from router.evaluation.dataset import (
    build_eval_items,
    resolve_groups,
    split_eval_items_3way,
    split_fingerprint,
    validate_split_fingerprint,
)
from router.evaluation.metrics import compute_metrics
from router.execution.scorer import score_candidate
from router.generation.extraction import extract_code_for
from router.generation.prompting import build_prompt
from router.live.metrics import live_to_sim
from router.live.runner import LiveRequest, LiveRunOutput, run_live_policy
from router.live.telemetry import GpuSampler, VllmQueueSampler, wait_until_idle
from router.models import build_client
from router.risk.risk_predictor import RiskPredictor
from router.simulation.engine import _percentile
from router.simulation.traffic import TrafficConfig, generate_arrival_times
from router.storage.records import read_records

DEFAULT_POLICIES = ["always_large", "always_small", "group_threshold", "group_threshold_load_aware"]
PATTERNS = ["low", "normal", "bursty"]
_PRINT_FIELDS = [
    "overall_pass_rate",
    "pct_to_large",
    "worst_group_final_failure_rate",
    "latency_p50_s",
    "latency_p95_s",
    "avg_queue_depth",
]


def _check_servers(models) -> None:
    for m in models:
        if m.backend != "openai_compatible":
            continue
        url = f"{m.base_url.rstrip('/')}/models"
        try:
            requests.get(url, timeout=10, headers={"Authorization": f"Bearer {m.api_key}"}).raise_for_status()
        except requests.RequestException as e:
            sys.exit(f"Model server for {m.name!r} not reachable at {url}: {e}")
        print(f"  {m.name}: {m.model_id} reachable at {m.base_url}")


def _score_all(output: LiveRunOutput, problems_by_item: list, workers: int) -> None:
    def score(r):
        if not r.generation.ok:
            r.passed, r.score_reason = False, "model_call_failed"
            return
        p = problems_by_item[r.item_idx]
        s = score_candidate(extract_code_for(p, r.generation.text), p)
        r.passed, r.score_reason = s.passed, s.reason

    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(score, output.results))


def _scaled_traffic(pattern: str, args) -> TrafficConfig:
    cfg = TrafficConfig(pattern=pattern, duration_s=args.duration_s, seed=args.seed)
    m = args.rate_multiplier
    cfg.low_rate *= m
    cfg.normal_rate *= m
    cfg.bursty_base_rate *= m
    cfg.bursty_burst_rate *= m
    return cfg


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="YAML with a 'small' and a 'large' model entry.")
    parser.add_argument("--records", required=True, help="Baseline records the risk model/thresholds were built from.")
    parser.add_argument("--cache-dir", default="data/cache")
    parser.add_argument("--benchmark", default="humaneval", help="humaneval, mbpp, or both: humaneval+mbpp")
    parser.add_argument("--group-classifier", default=None)
    parser.add_argument("--risk-predictor", required=True)
    parser.add_argument("--thresholds", required=True)
    parser.add_argument(
        "--force-predicted-groups",
        action="store_true",
        help="Route with the classifier's predicted group for every item (proposal Step 1's classifier arm).",
    )
    parser.add_argument("--calib-fraction", type=float, default=0.3)
    parser.add_argument("--test-fraction", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--patterns", default=",".join(PATTERNS))
    parser.add_argument("--policies", default=",".join(DEFAULT_POLICIES))
    parser.add_argument("--duration-s", type=float, default=300.0, help="Arrival window per (pattern, policy) run.")
    parser.add_argument(
        "--rate-multiplier",
        type=float,
        default=1.0,
        help="Scale all traffic rates (e.g. 2.0 to push the servers harder).",
    )
    parser.add_argument("--load-aware-target-depth", type=int, default=4)
    parser.add_argument("--random-p", type=float, default=0.5)
    parser.add_argument(
        "--use-server-priority",
        action="store_true",
        help="Send vLLM per-request priorities to the large server (required first, then optional by "
        "risk). The large server MUST be started with --scheduling-policy priority.",
    )
    parser.add_argument("--max-workers", type=int, default=512)
    parser.add_argument("--drain-timeout-s", type=float, default=900.0)
    parser.add_argument("--idle-timeout-s", type=float, default=600.0)
    parser.add_argument("--score-workers", type=int, default=8)
    parser.add_argument("--output-dir", default="data/results/live")
    args = parser.parse_args()

    patterns = [p.strip() for p in args.patterns.split(",") if p.strip()]
    policies = [p.strip() for p in args.policies.split(",") if p.strip()]

    cfg = load_run_config(args.config)
    by_name = {m.name: m for m in cfg.models}
    if "small" not in by_name or "large" not in by_name:
        sys.exit(f"{args.config} must define models named 'small' and 'large'.")
    small_client = build_client(by_name["small"])
    large_client = build_client(by_name["large"])

    # --- Same test partition as cli.run_experiment -----------------------
    problems = load_problems(args.benchmark, cache_dir=args.cache_dir, with_groups=True)
    problem_by_id = {p.task_id: p for p in problems}
    items = build_eval_items(problems, read_records(args.records))
    train, calib, test = split_eval_items_3way(
        items, calib_fraction=args.calib_fraction, test_fraction=args.test_fraction, seed=args.seed
    )
    if not test:
        sys.exit("No held-out test items -- check --records / --test-fraction.")
    thresholds = json.loads(Path(args.thresholds).read_text())
    calibrated_on = thresholds.get("records_path")
    if calibrated_on and Path(calibrated_on).resolve() != Path(args.records).resolve():
        sys.exit(
            f"{args.thresholds} was calibrated on {calibrated_on}, not {args.records}. Re-run "
            f"cli.train_risk_predictor and cli.calibrate_thresholds on {args.records} first "
            f"(this also stops synthetic-data thresholds from reaching a real GPU run)."
        )
    if "split" in thresholds:
        validate_split_fingerprint(
            thresholds["split"], split_fingerprint(train, calib, test), keys=("test_task_ids",)
        )
        print(f"Split verified against {args.thresholds}: {len(test)} held-out test problems.")
    else:
        print(f"WARNING: {args.thresholds} has no recorded split -- skipping verification.")

    print("Checking model servers...")
    _check_servers(cfg.models)

    classifier = GroupClassifier.load(args.group_classifier) if args.group_classifier else None
    routing_groups = resolve_groups(test, classifier, force_predicted=args.force_predicted_groups)
    report_groups = (
        resolve_groups(test, classifier, force_predicted=False) if args.force_predicted_groups else routing_groups
    )
    risks = RiskPredictor.load(args.risk_predictor).predict_proba([i.text for i in test], routing_groups)
    test_problems = [problem_by_id[i.task_id] for i in test]
    prompts = [build_prompt(p) for p in test_problems]

    global_tau = thresholds["global"]["threshold"]
    specs = build_baselines(
        global_tau=global_tau,
        group_thresholds={g: v["threshold"] for g, v in thresholds["groups"].items()},
        default_threshold=global_tau,
        random_p=args.random_p,
        random_seed=args.seed,
        load_aware_target_depth=args.load_aware_target_depth,
    )
    unknown = [p for p in policies if p not in specs]
    if unknown:
        sys.exit(f"Unknown policies {unknown}; choose from {sorted(specs)}")
    group_risk_budget = dict.fromkeys(ALL_GROUPS, thresholds["target_risk"])

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    requests_path = out_dir / "live_requests.jsonl"
    report_path = out_dir / "live_report.json"
    est_min = len(patterns) * len(policies) * (args.duration_s + 60) / 60
    print(
        f"\nPlan: {len(patterns)} pattern(s) x {len(policies)} policy(ies), {args.duration_s:.0f}s each "
        f"(~{est_min:.0f} min incl. drain). Priority scheduling: {'on' if args.use_server_priority else 'off'}."
    )

    report: dict = {
        "config": {k: v for k, v in vars(args).items()},
        "n_test_items": len(test),
        "group_source": "predicted" if args.force_predicted_groups else "reference",
        "results": {},
    }
    gpu = GpuSampler().start()

    for pattern in patterns:
        arrivals = generate_arrival_times(_scaled_traffic(pattern, args))
        if not arrivals:
            print(f"[{pattern}] no arrivals generated -- skipping.")
            continue
        item_order = align_to_arrivals(len(test), len(arrivals), seed=args.seed)
        ordered_risks = [risks[i] for i in item_order]
        ordered_groups = [routing_groups[i] for i in item_order]
        report["results"][pattern] = {}
        always_large_pass_rate = None
        print(f"\n=== traffic: {pattern} ({len(arrivals)} requests over {args.duration_s:.0f}s) ===")

        for policy in policies:
            spec = specs[policy]
            required = spec.compute_required(ordered_risks, ordered_groups)
            reqs = [
                LiveRequest(
                    slot=s, item_idx=item_order[s], arrival_s=arrivals[s],
                    risk=ordered_risks[s], escalate_required=required[s],
                )
                for s in range(len(arrivals))
            ]

            if not wait_until_idle([by_name["small"].base_url, by_name["large"].base_url], args.idle_timeout_s):
                print("  WARNING: servers still busy from the previous run; continuing anyway.")
            gpu.samples.clear()
            q_small = VllmQueueSampler(by_name["small"].base_url).start()
            q_large = VllmQueueSampler(by_name["large"].base_url).start()
            print(f"  running {policy} ...", flush=True)
            output = run_live_policy(
                reqs, prompts, small_client, large_client,
                target_depth=spec.target_depth,
                use_priority=args.use_server_priority,
                max_workers=args.max_workers,
                drain_timeout_s=args.drain_timeout_s,
            )
            q_small.stop()
            q_large.stop()
            gpu_summary = gpu.summary()

            _score_all(output, test_problems, args.score_workers)
            outcomes, sim_metrics = live_to_sim(output)
            if policy == "always_large":
                always_large_pass_rate = sum(o.passed for o in outcomes) / len(outcomes) if outcomes else None
            comparison = compute_metrics(
                outcomes, sim_metrics, test, item_order, report_groups,
                always_large_pass_rate=always_large_pass_rate,
                group_risk_budget=group_risk_budget,
            )

            n_err = sum(1 for r in output.results if not r.generation.ok)
            lags = [r.dispatch_lag_s for r in output.results]
            entry = asdict(comparison)
            entry["live"] = {
                "duration_s": output.duration_s,
                "n_sent": len(reqs),
                "n_answered": len(output.results),
                "n_timed_out": len(output.timed_out_slots),
                "n_call_errors": n_err,
                "dispatch_lag_p95_s": _percentile(lags, 0.95),
                "small_latency_p95_s": _percentile(
                    [r.total_latency_s for r in output.results if r.routed_to == "small"], 0.95),
                "large_latency_p95_s": _percentile(
                    [r.total_latency_s for r in output.results if r.routed_to == "large"], 0.95),
                "measured_gpu": gpu_summary,
                "vllm_queue_small": q_small.summary(),
                "vllm_queue_large": q_large.summary(),
            }
            report["results"][pattern][policy] = entry

            with requests_path.open("a", encoding="utf-8") as f:
                for r in output.results:
                    item = test[r.item_idx]
                    f.write(json.dumps({
                        "pattern": pattern, "policy": policy, "slot": r.slot, "task_id": item.task_id,
                        "group": routing_groups[r.item_idx], "risk": r.risk, "routed_to": r.routed_to,
                        "kind": r.kind.value, "arrival_s": r.arrival_s, "sent_s": r.sent_s,
                        "finished_s": r.finished_s, "large_inflight_at_arrival": r.large_inflight_at_arrival,
                        "passed": r.passed, "score_reason": r.score_reason,
                        "baseline_small_passed": item.small_passed, "baseline_large_passed": item.large_passed,
                        "completion_tokens": r.generation.completion_tokens, "call_error": r.generation.error,
                        "raw_response": r.generation.text,
                    }) + "\n")
            report_path.write_text(json.dumps(report, indent=2))  # save progress after every run

            row = ", ".join(f"{k}={getattr(comparison, k):.3g}" for k in _PRINT_FIELDS)
            warn = f"  [{n_err} call errors, {len(output.timed_out_slots)} unanswered]" if n_err or output.timed_out_slots else ""
            print(f"  {policy:28s} {row}{warn}")

    gpu.stop()
    print(f"\nPer-request log: {requests_path}\nReport: {report_path}")


if __name__ == "__main__":
    main()
