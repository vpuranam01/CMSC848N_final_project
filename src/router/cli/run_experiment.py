"""Run the full baseline comparison (always-small / always-large / random /
global threshold / group thresholds / group thresholds + load-aware) under
each traffic pattern (low/normal/bursty), per the proposal's Baselines and
Metrics section -- and run it TWICE: once using each item's reference group
label (when it has one) and once FORCING the classifier's prediction for
every item, per proposal Step 1: "We should evaluate the thresholds using
both benchmark-provided groups and classifier-predicted groups. This
separates the quality of the calibration method from the quality of the
group classifier." Thresholds are calibrated once (on reference labels, by
cli.calibrate_thresholds) and held fixed across both arms here -- only the
group assignment used at evaluation time varies, which is exactly what
isolates "classifier error" as the thing being measured.

A THIRD arm, "predicted_labels_recalibrated", is the deployable variant:
it routes with the classifier's predicted groups using thresholds that were
ALSO calibrated on predicted groups (cli.calibrate_thresholds stores these
under "predicted_calibration"). Its per-group guarantee applies to the
predicted groups, so besides the usual metrics (bucketed by reference group,
comparable across all three arms) it also reports each policy's
small-retained failure rate per PREDICTED group ("by_routing_group").

Evaluates on the TEST partition of a 3-way train/calibration/test split
(--calib-fraction and --test-fraction here must match the values passed to
cli.train_risk_predictor and cli.calibrate_thresholds, so all three agree
on one partition). The test partition is never touched by training or
calibration.

Usage:
    python -m router.cli.run_experiment \\
        --records data/results/baseline.jsonl \\
        --group-classifier data/cache/group_classifier.joblib \\
        --risk-predictor data/cache/risk_predictor.joblib \\
        --thresholds data/cache/thresholds.json
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from router.classification.group_classifier import GroupClassifier
from router.data.groups import ALL_GROUPS
from router.data.benchmarks import load_problems
from router.evaluation.baselines import align_to_arrivals, build_baselines, run_baseline
from router.evaluation.dataset import (
    EvalItem,
    build_eval_items,
    resolve_groups,
    split_eval_items_3way,
    split_fingerprint,
    validate_split_fingerprint,
)
from router.evaluation.failure_analysis import find_failure_examples
from router.evaluation.metrics import compute_metrics
from router.risk.risk_predictor import RiskPredictor
from router.simulation.traffic import TrafficConfig, generate_arrival_times
from router.storage.records import read_records

PATTERNS = ["low", "normal", "bursty"]
_METRIC_FIELDS = [
    "overall_pass_rate",
    "pct_to_large",
    "worst_group_small_retained_failure_rate",
    "worst_group_final_failure_rate",
    "missed_escalations",
    "unnecessary_escalations",
    "gpu_utilization",
    "latency_p95_s",
]


def _run_one_group_source(
    label: str,
    eval_items: list[EvalItem],
    routing_groups: list[str],
    report_groups: list[str],
    risk_model: RiskPredictor,
    specs: dict,
    group_risk_budget: dict,
    args,
    also_report_by_routing_group: bool = False,
) -> dict:
    """Run all patterns x baselines for one choice of ROUTING group
    assignment (`routing_groups`: which group is used to pick a threshold
    and thus make the escalate/no-escalate decision -- this is what
    varies between the reference-label and predicted-label arms).

    `report_groups` is deliberately a SEPARATE, FIXED argument (always the
    reference labels, passed identically to both arms by the caller) used
    only for bucketing outcomes into per-group metrics. This was a real
    bug: compute_metrics used to receive the SAME `groups` list used for
    routing, so a baseline whose routing decision doesn't depend on group
    at all (e.g. always_small, which ignores group and risk entirely)
    could still show a different worst-group failure rate between the two
    arms -- purely because the same, identical outcomes were being
    re-bucketed into different groups, not because routing behavior
    changed. Concretely: always_small's overall_pass_rate was bit-for-bit
    identical between arms, but its worst_group_final_failure_rate jumped
    from ~0.60 to 1.0 purely from relabeling. Using a fixed `report_groups`
    for every arm means any metric difference between arms now reflects
    only the effect of different ROUTING decisions, not reporting noise.

    Risk is recomputed here (not passed in) using `routing_groups`, since
    group is a feature of RiskPredictor -- the same item can get a
    different risk score depending on which group it's assigned for
    routing purposes.
    """
    risks = risk_model.predict_proba([i.text for i in eval_items], routing_groups)
    report: dict[str, dict] = {}

    for pattern in PATTERNS:
        arrival_times = generate_arrival_times(
            TrafficConfig(pattern=pattern, duration_s=args.duration_s, seed=args.seed)
        )
        if not arrival_times:
            print(f"[{label}/{pattern}] no arrivals generated -- skipping.")
            continue
        item_order = align_to_arrivals(len(eval_items), len(arrival_times), seed=args.seed)

        # always_large's pass/fail never depends on queueing/timing (every
        # request escalates and outcome.passed is exactly large_passed), so
        # this is computed directly rather than by running that baseline's
        # simulation just to throw the result away.
        always_large_pass_rate = sum(
            eval_items[item_order[i]].large_passed for i in range(len(item_order))
        ) / len(item_order)

        report[pattern] = {}
        print(f"\n=== group source: {label} | traffic: {pattern} ({len(arrival_times)} requests) ===")
        for name, spec in specs.items():
            outcomes, sim_metrics = run_baseline(
                spec, eval_items, risks, routing_groups, arrival_times, item_order,
                concurrency=args.concurrency,
            )
            comparison = compute_metrics(
                outcomes, sim_metrics, eval_items, item_order, report_groups,
                always_large_pass_rate=always_large_pass_rate,
                group_risk_budget=group_risk_budget,
            )
            report[pattern][name] = asdict(comparison)
            if also_report_by_routing_group:
                by_routing = compute_metrics(
                    outcomes, sim_metrics, eval_items, item_order, routing_groups,
                    always_large_pass_rate=always_large_pass_rate,
                    group_risk_budget=group_risk_budget,
                )
                report[pattern][name]["by_routing_group"] = {
                    "small_retained_failure_rate": by_routing.small_retained_failure_rate,
                    "worst_group_small_retained_failure_rate": by_routing.worst_group_small_retained_failure_rate,
                    "n_groups_exceeding_budget": by_routing.n_groups_exceeding_budget,
                }

            def _fmt(f: str) -> str:
                v = getattr(comparison, f)
                return f"{f}={'n/a' if v is None else f'{v:.3g}'}"

            row = ", ".join(_fmt(f) for f in _METRIC_FIELDS)
            print(f"  {name:28s} {row}")

            if pattern == "normal" and name == "group_threshold_load_aware":
                failures = find_failure_examples(
                    outcomes, eval_items, item_order, report_groups, risks, max_examples=10
                )
                report[pattern][name]["failure_examples"] = {
                    k: [vars(e) for e in v] for k, v in failures.items()
                }
                print(f"\n  -- failure inspection ({label}, {name}, {pattern} traffic) --")
                print("  Missed escalations (stayed small, small failed), by descending risk:")
                for e in failures["missed_escalations"]:
                    print(f"    {e.task_id:15s} group={e.group:22s} risk={e.risk:.3f}")
                print("  Double failures (escalated, large model ALSO failed, small would've failed too):")
                for e in failures["double_failures"]:
                    print(f"    {e.task_id:15s} group={e.group:22s} risk={e.risk:.3f}")
                print("  Harmful escalations (escalated, large FAILED, but small would've PASSED):")
                for e in failures["harmful_escalations"]:
                    print(f"    {e.task_id:15s} group={e.group:22s} risk={e.risk:.3f}")
                print()

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", required=True)
    parser.add_argument("--benchmark", default="humaneval", help="humaneval, mbpp, or both: humaneval+mbpp")
    parser.add_argument("--cache-dir", default="data/cache")
    parser.add_argument("--group-classifier", default=None)
    parser.add_argument("--risk-predictor", required=True)
    parser.add_argument("--thresholds", required=True)
    parser.add_argument("--calib-fraction", type=float, default=0.3)
    parser.add_argument(
        "--test-fraction",
        type=float,
        default=0.3,
        help="Must match the value used in cli.train_risk_predictor / cli.calibrate_thresholds.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--duration-s", type=float, default=600.0)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--load-aware-target-depth", type=int, default=4)
    parser.add_argument("--random-p", type=float, default=0.5)
    parser.add_argument("--output", default="data/results/experiment_report.json")
    args = parser.parse_args()

    problems = load_problems(args.benchmark, cache_dir=args.cache_dir, with_groups=True)
    records = read_records(args.records)
    items = build_eval_items(problems, records)

    train_items, calib_items, eval_items = split_eval_items_3way(
        items, calib_fraction=args.calib_fraction, test_fraction=args.test_fraction, seed=args.seed
    )
    if not eval_items:
        raise ValueError("No held-out test items to evaluate on -- check --records/--test-fraction.")
    print(f"Evaluating on {len(eval_items)} held-out TEST items (never used for training or calibration).")
    fingerprint = split_fingerprint(train_items, calib_items, eval_items)

    group_classifier = (
        GroupClassifier.load(args.group_classifier) if args.group_classifier else None
    )
    has_reference = any(i.true_group is not None for i in eval_items)
    if not has_reference and group_classifier is None:
        raise ValueError(
            "No item has a reference group and no --group-classifier was given -- nothing to route with."
        )

    reference_groups = resolve_groups(eval_items, group_classifier, force_predicted=False)
    if group_classifier is not None:
        predicted_groups = resolve_groups(eval_items, group_classifier, force_predicted=True)
    else:
        predicted_groups = None
        print(
            "No --group-classifier given -- skipping the 'classifier predicted tag' arm "
            "(proposal Step 1's other ablation); only reference-label routing will run."
        )

    thresholds = json.loads(Path(args.thresholds).read_text())
    if "split" in thresholds:
        validate_split_fingerprint(thresholds["split"], fingerprint, keys=("test_task_ids",))
        print(f"Split verified against {args.thresholds}: test partition matches calibration's.")
    else:
        print(f"WARNING: {args.thresholds} has no recorded split -- skipping verification.")

    global_tau = thresholds["global"]["threshold"]
    group_thresholds = {g: v["threshold"] for g, v in thresholds["groups"].items()}
    # Budget for EVERY possible group, not just ones that appeared during
    # calibration -- a group with zero calibration representation (so not
    # even a key in group_thresholds) would otherwise be silently skipped
    # by compute_metrics' `g in group_risk_budget` check, regardless of
    # how bad its failure rate is. All groups share one target_risk here,
    # so this is just making that budget apply everywhere it should.
    group_risk_budget = dict.fromkeys(ALL_GROUPS, thresholds["target_risk"])

    def _specs(global_tau: float, group_thresholds: dict[str, float]) -> dict:
        return build_baselines(
            global_tau=global_tau,
            group_thresholds=group_thresholds,
            default_threshold=global_tau,
            random_p=args.random_p,
            random_seed=args.seed,
            load_aware_target_depth=args.load_aware_target_depth,
        )

    # Any group missing from group_thresholds (never seen during calibration,
    # not even as a fallback entry) falls back to the calibrated GLOBAL
    # threshold, not build_baselines' hardcoded 0.5 default -- a real bug
    # once (0.5 vs global_tau 0.641 silently flipped decisions).
    specs = _specs(global_tau, group_thresholds)

    risk_model = RiskPredictor.load(args.risk_predictor)

    # report_groups is ALWAYS reference_groups, for both arms -- see
    # _run_one_group_source's docstring for why using each arm's own
    # routing groups for reporting too would confound "routing changed"
    # with "we relabeled identical outcomes into different buckets".
    full_report: dict[str, dict] = {}
    full_report["reference_labels"] = _run_one_group_source(
        "reference_labels", eval_items, reference_groups, reference_groups,
        risk_model, specs, group_risk_budget, args,
    )
    if predicted_groups is not None:
        full_report["predicted_labels"] = _run_one_group_source(
            "predicted_labels", eval_items, predicted_groups, reference_groups,
            risk_model, specs, group_risk_budget, args,
        )

        n_disagree = sum(1 for a, b in zip(reference_groups, predicted_groups, strict=True) if a != b)
        print(
            f"\n=== classifier-vs-reference group disagreement: "
            f"{n_disagree}/{len(eval_items)} items ({n_disagree / len(eval_items):.1%}) ==="
        )
        print("Effect on the policy that actually depends on group (group_threshold_load_aware), "
              "'normal' traffic:")
        ref_cmp = full_report["reference_labels"].get("normal", {}).get("group_threshold_load_aware", {})
        pred_cmp = full_report["predicted_labels"].get("normal", {}).get("group_threshold_load_aware", {})
        def _fmt3(v):
            return "n/a" if v is None else f"{v:.3g}"

        for field in ("overall_pass_rate", "worst_group_final_failure_rate", "pct_to_large"):
            rv, pv = ref_cmp.get(field), pred_cmp.get(field)
            print(f"  {field:35s} reference={_fmt3(rv):>10} predicted={_fmt3(pv):>10}")

        recal = thresholds.get("predicted_calibration")
        if recal:
            r_global = recal["global"]["threshold"]
            r_groups = {g: v["threshold"] for g, v in recal["groups"].items()}
            print(f"\nRecalibrated-on-predicted-groups thresholds: global={r_global:.3f}, "
                  + ", ".join(f"{g}={t:.3f}" for g, t in r_groups.items()))
            full_report["predicted_labels_recalibrated"] = _run_one_group_source(
                "predicted_labels_recalibrated", eval_items, predicted_groups, reference_groups,
                risk_model, _specs(r_global, r_groups), group_risk_budget, args,
                also_report_by_routing_group=True,
            )
            rc = full_report["predicted_labels_recalibrated"].get("normal", {}).get("group_threshold", {})
            print("\nDeployable arm (predicted groups, recalibrated), group_threshold, 'normal' traffic:")
            print(f"  overall_pass_rate={_fmt3(rc.get('overall_pass_rate'))}  pct_to_large={_fmt3(rc.get('pct_to_large'))}")
            byr = rc.get("by_routing_group", {})
            print("  small-retained failure rate per PREDICTED group (target "
                  f"{thresholds['target_risk']}): "
                  + ", ".join(f"{g}={_fmt3(v)}" for g, v in byr.get("small_retained_failure_rate", {}).items()))
        else:
            print("\n(thresholds file has no 'predicted_calibration' -- re-run cli.calibrate_thresholds "
                  "with --group-classifier to get the recalibrated arm)")

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(full_report, indent=2))
    print(f"\nSaved full report to {args.output}")


if __name__ == "__main__":
    main()
