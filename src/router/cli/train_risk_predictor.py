"""Train and evaluate the small-model failure-risk predictor (proposal
Step 2) from a baseline-run RunRecord file.

Needs run_baseline output with both "small" and "large" records per
problem (see cli.run_baseline). Group labels come from the benchmark's
own tags when present, otherwise from a trained GroupClassifier (see
cli.train_group_classifier) -- i.e. this already runs the "classifier's
predicted tag" path from proposal Step 1 for untagged benchmarks like
HumanEval.

Usage:
    python -m router.cli.train_risk_predictor \\
        --records data/results/baseline.jsonl \\
        --group-classifier data/cache/group_classifier.joblib \\
        --model-out data/cache/risk_predictor.joblib
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from CMSC848N_final_project.src.router.classification.group_classifier import GroupClassifier
from CMSC848N_final_project.src.router.data.humaneval import load_humaneval
from CMSC848N_final_project.src.router.evaluation.dataset import (
    build_eval_items,
    resolve_groups,
    split_eval_items_3way,
    split_fingerprint,
)
from CMSC848N_final_project.src.router.risk.risk_predictor import RiskPredictor
from CMSC848N_final_project.src.router.storage.records import read_records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", required=True)
    parser.add_argument("--benchmark", default="humaneval")
    parser.add_argument("--cache-dir", default="data/cache")
    parser.add_argument("--group-classifier", default=None)
    parser.add_argument("--model-out", default="data/cache/risk_predictor.joblib")
    parser.add_argument("--report-out", default="data/cache/risk_predictor_report.json")
    parser.add_argument("--calib-fraction", type=float, default=0.3)
    parser.add_argument(
        "--test-fraction",
        type=float,
        default=0.3,
        help="Reserved (not used here) but MUST match cli.run_experiment's value so "
        "the three CLIs agree on one train/calib/test partition.",
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    if args.benchmark != "humaneval":
        raise ValueError(f"Unsupported benchmark: {args.benchmark!r}")
    problems = load_humaneval(cache_dir=args.cache_dir, with_groups=True)
    records = read_records(args.records)
    items = build_eval_items(problems, records)
    print(f"Joined {len(items)} problems with both small+large results.")

    group_classifier = (
        GroupClassifier.load(args.group_classifier) if args.group_classifier else None
    )

    train_items, calib_items, test_items = split_eval_items_3way(
        items, calib_fraction=args.calib_fraction, test_fraction=args.test_fraction, seed=args.seed
    )
    print(
        f"Train: {len(train_items)}, calibration: {len(calib_items)}, "
        f"test (untouched here, reserved for cli.run_experiment): {len(test_items)}"
    )

    train_groups = resolve_groups(train_items, group_classifier)
    model = RiskPredictor().fit(
        [i.text for i in train_items], train_groups, [not i.small_passed for i in train_items]
    )

    if calib_items:
        calib_groups = resolve_groups(calib_items, group_classifier)
        result = model.evaluate(
            [i.text for i in calib_items], calib_groups, [not i.small_passed for i in calib_items]
        )
        print(f"\nHeld-out base failure rate: {result.base_fail_rate:.3f}")
        print(f"Held-out AUC:   {result.auc}")
        print(f"Held-out logloss: {result.log_loss:.3f}")
        print(f"Held-out brier:   {result.brier:.3f}")
    else:
        result = None
        print("Not enough data for a calibration split -- skipping held-out evaluation.")

    model.save(args.model_out)
    Path(args.report_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report_out).write_text(
        json.dumps(
            {
                "n_train": len(train_items),
                "n_calib": len(calib_items),
                "base_fail_rate": result.base_fail_rate if result else None,
                "auc": result.auc if result else None,
                "log_loss": result.log_loss if result else None,
                "brier": result.brier if result else None,
                "seed": args.seed,
                "calib_fraction": args.calib_fraction,
                "test_fraction": args.test_fraction,
                "records_path": args.records,
                # Exact task_id membership, so calibrate_thresholds can verify
                # its own split agrees with this one before calibrating --
                # matching --seed/--fraction flags is a convention that can
                # silently drift; comparing actual task_ids catches that.
                "split": split_fingerprint(train_items, calib_items, test_items),
            },
            indent=2,
        )
    )
    print(f"\nSaved model to {args.model_out}, report to {args.report_out}")


if __name__ == "__main__":
    main()
