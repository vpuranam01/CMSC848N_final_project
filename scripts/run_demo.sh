#!/bin/bash
# One-command local demo of the full routing pipeline: group classifier ->
# risk predictor -> threshold calibration -> 6-baseline x 3-traffic-pattern
# comparison. No GPU required.
#
# IMPORTANT: this runs on SYNTHETIC mock model data (generate_demo_data.py),
# not real model generations -- it demonstrates the pipeline MECHANICS, not
# routing quality. The one piece of REAL evidence in this project (the
# group classifier's in-domain vs. out-of-domain accuracy) is included as
# step 3 below and is called out explicitly when it runs.
#
# Requirements: `pip install -e ".[dev]"` once; internet access on first
# run only (downloads HumanEval ~45KB and DeepMind CodeContests ~115MB,
# both cached under data/ afterward).
#
# Usage: bash scripts/run_demo.sh

set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src

mkdir -p data/cache data/results

echo "=== [1/5] Generating synthetic small/large mock results over 80 HumanEval problems ==="
echo "    (MOCK DATA -- see header of generate_demo_data.py for why)"
python -m router.cli.generate_demo_data --limit 80 --output data/results/demo_baseline.jsonl

echo
echo "=== [2/5] Training the group classifier on REAL CodeContests data ==="
python -m router.cli.train_group_classifier \
    --model-out data/cache/demo_group_classifier.joblib \
    --report-out data/cache/demo_group_classifier_report.json

echo
echo "=== [3/5] REAL EVIDENCE: cross-domain check (CodeContests -> HumanEval) ==="
echo "    This is the one real result in this project -- no mock data involved."
python -m router.cli.eval_group_classifier_cross_domain \
    --group-classifier data/cache/demo_group_classifier.joblib \
    --report-out data/cache/demo_cross_domain_report.json

echo
echo "=== [4/5] Training risk predictor + calibrating thresholds (MOCK DATA) ==="
python -m router.cli.train_risk_predictor \
    --records data/results/demo_baseline.jsonl \
    --group-classifier data/cache/demo_group_classifier.joblib \
    --model-out data/cache/demo_risk_predictor.joblib \
    --report-out data/cache/demo_risk_predictor_report.json
python -m router.cli.calibrate_thresholds \
    --records data/results/demo_baseline.jsonl \
    --group-classifier data/cache/demo_group_classifier.joblib \
    --risk-predictor data/cache/demo_risk_predictor.joblib \
    --risk-predictor-report data/cache/demo_risk_predictor_report.json \
    --thresholds-out data/cache/demo_thresholds.json \
    --target-risk 0.6 --min-calib-size 3

echo
echo "=== [5/5] Running the 6-baseline x 3-traffic-pattern comparison (MOCK DATA -- pipeline validation only) ==="
python -m router.cli.run_experiment \
    --records data/results/demo_baseline.jsonl \
    --group-classifier data/cache/demo_group_classifier.joblib \
    --risk-predictor data/cache/demo_risk_predictor.joblib \
    --thresholds data/cache/demo_thresholds.json \
    --duration-s 120 \
    --output data/results/demo_experiment_report.json

echo
echo "=== Demo complete ==="
echo "Real evidence:        data/cache/demo_cross_domain_report.json"
echo "Pipeline-validation:  data/results/demo_experiment_report.json"
