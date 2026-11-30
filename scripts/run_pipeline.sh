#!/bin/bash
# Downstream pipeline on REAL baseline results (CPU only, runs on the laptop):
# merge small+large records -> risk predictor -> per-group thresholds ->
# 6-baseline x 3-traffic-pattern experiment. Every output is prefixed with TAG
# so test-pair runs (e.g. Nexus 0.5B/1.5B) never mix with the real 1.5B/7B data.
#
# Usage:
#   [BENCHMARK=humaneval+mbpp] bash scripts/run_pipeline.sh TAG SMALL LARGE [extra calibrate_thresholds args]
# SMALL and LARGE are a records file each, or several joined with commas
# (e.g. the HumanEval and the MBPP file for that model). BENCHMARK (default
# humaneval) must cover every problem in them.
# Example:
#   bash scripts/run_pipeline.sh nexus_0.5b_1.5b \
#       data/results/nexus/nexus_baseline_small_qwen2.5-coder-0.5b-instruct.jsonl \
#       data/results/nexus/nexus_baseline_large_qwen2.5-coder-1.5b-instruct.jsonl
#
# The group classifier is trained only on CodeContests (never on HumanEval), so
# the existing data/cache/group_classifier.joblib is reused if present.

set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src
PY="${PY:-.venv/bin/python}"
BENCHMARK="${BENCHMARK:-humaneval}"

TAG="${1:?usage: run_pipeline.sh TAG SMALL.jsonl LARGE.jsonl [calibrate args]}"
SMALL="${2:?small-model records}"
LARGE="${3:?large-model records}"
shift 3

GC=data/cache/group_classifier.joblib
REC="data/results/${TAG}_baseline.jsonl"
RP="data/cache/${TAG}_risk_predictor.joblib"
RPR="data/cache/${TAG}_risk_predictor_report.json"
TH="data/cache/${TAG}_thresholds.json"
EXP="data/results/${TAG}_experiment_report.json"

mkdir -p data/cache data/results
IFS=, read -r -a SMALL_FILES <<< "$SMALL"
IFS=, read -r -a LARGE_FILES <<< "$LARGE"
for f in "${SMALL_FILES[@]}" "${LARGE_FILES[@]}"; do [[ -s "$f" ]] || { echo "missing or empty: $f" >&2; exit 1; }; done
cat "${SMALL_FILES[@]}" "${LARGE_FILES[@]}" > "$REC.tmp" && mv "$REC.tmp" "$REC"
n_small=$(cat "${SMALL_FILES[@]}" | wc -l | tr -d ' ')
n_large=$(cat "${LARGE_FILES[@]}" | wc -l | tr -d ' ')
echo "== $REC: $(wc -l < "$REC" | tr -d ' ') records (small $n_small, large $n_large), benchmark $BENCHMARK"

if [[ ! -f "$GC" ]]; then
  echo "== [0/3] training group classifier on CodeContests"
  "$PY" -m router.cli.train_group_classifier --model-out "$GC"
fi

echo "== [1/3] risk predictor"
"$PY" -m router.cli.train_risk_predictor --records "$REC" --benchmark "$BENCHMARK" --group-classifier "$GC" \
    --model-out "$RP" --report-out "$RPR"

echo "== [2/3] per-group thresholds"
"$PY" -m router.cli.calibrate_thresholds --records "$REC" --benchmark "$BENCHMARK" --group-classifier "$GC" \
    --risk-predictor "$RP" --risk-predictor-report "$RPR" --thresholds-out "$TH" "$@"

echo "== [3/3] baseline comparison"
"$PY" -m router.cli.run_experiment --records "$REC" --benchmark "$BENCHMARK" --group-classifier "$GC" \
    --risk-predictor "$RP" --thresholds "$TH" --output "$EXP"

echo "== done: $RPR, $TH, $EXP"
