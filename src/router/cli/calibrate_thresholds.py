"""Calibrate the global and per-group risk thresholds (proposal Step 3)
on a held-out calibration split -- never the data the risk predictor was
trained on.

Usage:
    python -m router.cli.calibrate_thresholds \\
        --records data/results/baseline.jsonl \\
        --group-classifier data/cache/group_classifier.joblib \\
        --risk-predictor data/cache/risk_predictor.joblib \\
        --target-risk 0.2
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from router.calibration.thresholds import calibrate_global_threshold, calibrate_group_thresholds
from router.classification.group_classifier import GroupClassifier
from router.data.benchmarks import load_problems
from router.evaluation.dataset import (
    build_eval_items,
    resolve_groups,
    split_eval_items_3way,
    split_fingerprint,
    validate_split_fingerprint,
)
from router.risk.risk_predictor import RiskPredictor
from router.storage.records import read_records


def _calibrate(calib_items, groups, risk_model, args, label):
    """Global + per-group thresholds on `calib_items` under one group
    assignment (reference or classifier-predicted)."""
    risks = risk_model.predict_proba([i.text for i in calib_items], groups)
    failed = [not i.small_passed for i in calib_items]

    global_result = calibrate_global_threshold(risks, failed, args.target_risk)
    print(f"\n[{label}] Global threshold: {global_result.threshold:.3f} (achieved risk {global_result.achieved_risk})")

    group_risks: dict[str, list[float]] = {}
    group_failed: dict[str, list[bool]] = {}
    for g, r, f in zip(groups, risks, failed, strict=True):
        group_risks.setdefault(g, []).append(r)
        group_failed.setdefault(g, []).append(f)

    group_results = calibrate_group_thresholds(
        group_risks, group_failed, args.target_risk, min_calib_size=args.min_calib_size
    )
    print(f"[{label}] Per-group thresholds:")
    for g, res in group_results.items():
        fallback = " (fallback to global)" if res.fallback_to_global else ""
        print(f"  {g:25s} tau={res.threshold:.3f}  n={res.n_calib}{fallback}")
    return global_result, group_results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", required=True)
    parser.add_argument("--benchmark", default="humaneval", help="humaneval, mbpp, or both: humaneval+mbpp")
    parser.add_argument("--cache-dir", default="data/cache")
    parser.add_argument("--group-classifier", default=None)
    parser.add_argument("--risk-predictor", required=True)
    parser.add_argument("--target-risk", type=float, default=0.2)
    parser.add_argument("--min-calib-size", type=int, default=20)
    parser.add_argument(
        "--calib-fraction",
        type=float,
        default=0.3,
        help="Must match the value used in cli.train_risk_predictor so this "
        "calibrates on exactly the held-out split the risk model never trained on.",
    )
    parser.add_argument(
        "--test-fraction",
        type=float,
        default=0.3,
        help="Must match cli.run_experiment's value -- it evaluates on the third "
        "(test) partition, which calibration must never see.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--thresholds-out", default="data/cache/thresholds.json")
    parser.add_argument(
        "--risk-predictor-report",
        default="data/cache/risk_predictor_report.json",
        help="cli.train_risk_predictor's --report-out. If present, its recorded "
        "split is checked against this run's split before calibrating -- set to "
        "'' to skip the check (e.g. if that report isn't available).",
    )
    args = parser.parse_args()

    problems = load_problems(args.benchmark, cache_dir=args.cache_dir, with_groups=True)
    records = read_records(args.records)
    items = build_eval_items(problems, records)

    train_items, calib_items, test_items = split_eval_items_3way(
        items, calib_fraction=args.calib_fraction, test_fraction=args.test_fraction, seed=args.seed
    )
    if not calib_items:
        raise ValueError("No calibration items -- check --records/--calib-fraction.")

    fingerprint = split_fingerprint(train_items, calib_items, test_items)
    if args.risk_predictor_report and Path(args.risk_predictor_report).exists():
        upstream = json.loads(Path(args.risk_predictor_report).read_text())
        if "split" in upstream:
            validate_split_fingerprint(
                upstream["split"], fingerprint, keys=("train_task_ids", "calib_task_ids")
            )
            print(f"Split verified against {args.risk_predictor_report}.")
    elif args.risk_predictor_report:
        print(
            f"WARNING: {args.risk_predictor_report} not found -- skipping split "
            "verification against the risk predictor's training data."
        )

    print(f"Calibrating on {len(calib_items)} held-out items (test partition untouched).")

    group_classifier = (
        GroupClassifier.load(args.group_classifier) if args.group_classifier else None
    )
    risk_model = RiskPredictor.load(args.risk_predictor)

    groups = resolve_groups(calib_items, group_classifier)
    global_result, group_results = _calibrate(calib_items, groups, risk_model, args, "reference labels")

    # Same calibration items, but grouped (and risk-scored, since group is a
    # risk feature) by the CLASSIFIER's prediction for every item. This is
    # the deployable variant: at serving time only predicted groups exist,
    # and the per-group guarantee holds for the groups the thresholds were
    # calibrated on. cli.run_experiment evaluates it as a third arm
    # ("predicted_labels_recalibrated").
    predicted_calibration = None
    if group_classifier is not None:
        pred_groups = resolve_groups(calib_items, group_classifier, force_predicted=True)
        p_global, p_groups = _calibrate(calib_items, pred_groups, risk_model, args, "classifier-predicted groups")
        predicted_calibration = {
            "global": asdict(p_global),
            "groups": {g: asdict(res) for g, res in p_groups.items()},
        }

    Path(args.thresholds_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.thresholds_out).write_text(
        json.dumps(
            {
                "target_risk": args.target_risk,
                "min_calib_size": args.min_calib_size,
                "global": asdict(global_result),
                "groups": {g: asdict(res) for g, res in group_results.items()},
                "predicted_calibration": predicted_calibration,
                "seed": args.seed,
                "calib_fraction": args.calib_fraction,
                "test_fraction": args.test_fraction,
                "records_path": args.records,
                # So cli.run_experiment can verify its test split matches the
                # one that was (by construction) held out here.
                "split": fingerprint,
            },
            indent=2,
        )
    )
    print(f"\nSaved thresholds to {args.thresholds_out}")


if __name__ == "__main__":
    main()
