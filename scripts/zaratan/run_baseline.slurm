#!/bin/bash
# Runs the small model, then the large model, sequentially on ONE A100 --
# per the class allocation rules ("start with one A100 or a fractional A100
# when possible; do not use multiple GPUs unless your project actually
# requires it"). The server and client share this single job/node, so no
# cross-job networking is needed and the GPU is released the moment both
# benchmark passes finish (no idle session left behind).
#
# Run scripts/zaratan/setup_login_node.sh first -- this job assumes the
# venv, HumanEval cache, and model weights already exist in scratch, since
# compute nodes cannot reach the internet.
#
#SBATCH -J router-baseline
#SBATCH -A cmsc848n-class
#SBATCH --partition=gpu
#SBATCH --gpus=a100:1
#SBATCH --time=01:30:00          # smoke did 3 problems x 2 models in 3m39s; 164 problems fits well inside this
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH -o logs/router-baseline-%j.out
#SBATCH -e logs/router-baseline-%j.err
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=vpuranam@umd.edu

set -euo pipefail
source "${SCRATCH_DIR:=/scratch/zt1/project/cmsc848n/user/$USER}/risk-aware-router/scripts/zaratan/lib_vllm.sh"
zaratan_env   # env vars, modules, cleanup trap; see lib_vllm.sh
cd "$PROJECT_DIR"
mkdir -p logs data/results

SMALL_MODEL="Qwen/Qwen2.5-Coder-1.5B-Instruct"
LARGE_MODEL="Qwen/Qwen2.5-Coder-7B-Instruct"
PORT=8000
# BENCHMARK=mbpp (or humaneval+mbpp) at submit time; MBPP is 960 problems,
# so give it more time, e.g. --time=03:00:00. BENCHMARK=apps (2581 problems,
# needs data/cache/apps/apps_prepared.jsonl copied over) wants --time=10:00:00.
# LIMIT=N runs only the first N problems (a trial run); it writes to a
# separate *_limitN file so it never mixes with the full run.
# RESUME=1 keeps an existing output file and skips what it already has
# (resubmit with this after a job hits its time limit).
BENCHMARK="${BENCHMARK:-humaneval}"
LIMIT="${LIMIT:-}"
RESUME="${RESUME:-0}"
if [[ "$BENCHMARK" == humaneval ]]; then
  OUT=data/results/zaratan_baseline.jsonl   # name kept from the original HumanEval run
else
  OUT="data/results/zaratan_${BENCHMARK//+/_}_baseline${LIMIT:+_limit$LIMIT}.jsonl"
fi

# run_baseline APPENDS. A leftover file from an earlier/failed run would mix
# into this one, so move it aside rather than delete it -- unless RESUME=1.
if [[ "$RESUME" == 1 ]]; then
  log "RESUME=1: continuing $OUT ($( [[ -s "$OUT" ]] && wc -l < "$OUT" || echo 0) records so far)"
elif [[ -s "$OUT" ]]; then
  mv "$OUT" "${OUT%.jsonl}.before_${SLURM_JOB_ID}.jsonl"
  log "moved existing $OUT aside to ${OUT%.jsonl}.before_${SLURM_JOB_ID}.jsonl"
fi

RESULT_FILES+=("$OUT")
stage_venv
preflight "$SMALL_MODEL" "$LARGE_MODEL"

run_model() {
  local model="$1" config="$2" tag="$3"
  local logf="logs/vllm_${SLURM_JOB_ID}_${tag}.log"

  # shellcheck disable=SC2086  # VLLM_EXTRA_ARGS is intentionally word-split
  start_vllm - "$PORT" "$logf" "$model" ${VLLM_EXTRA_ARGS:-}
  wait_healthy "$VLLM_PID" "$PORT" "$logf" "${HEALTH_TIMEOUT_S:-1200}"

  log "=== baseline ($BENCHMARK) for $model ==="
  "$PY" -m router.cli.run_baseline --config "$config" --benchmark "$BENCHMARK" --output "$OUT" \
    ${LIMIT:+--limit "$LIMIT"}

  stop_vllm "$VLLM_PID"
}

run_model "$SMALL_MODEL" configs/zaratan_small.yaml small
run_model "$LARGE_MODEL" configs/zaratan_large.yaml large

log "Done: $OUT has $(wc -l < "$OUT") records (expect 2 x the problem count: 164 humaneval, 960 mbpp, 378 mbpp_plus, 2581 apps)"
