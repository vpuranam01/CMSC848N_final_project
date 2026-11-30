#!/bin/bash
# GPU smoke test: the same pipeline as run_baseline.slurm, limited to 3
# HumanEval problems per model. Run it before the full baseline.
# Sequential on ONE A100 (class rule: one GPU unless the project needs more).
#
# Submit from the project dir on scratch:
#   cd $SCRATCH_DIR/risk-aware-router
#   SCRATCH_DIR=/scratch/zt1/project/cmsc848n/user/vpuranam sbatch scripts/zaratan/smoke.slurm
#
# Knobs, set as environment variables at submit time:
#   VLLM_EXTRA_ARGS="--enforce-eager"  skip torch.compile + CUDA graphs (faster startup, slower decode)
#   HEALTH_TIMEOUT_S=1200              per-model startup budget; a crash is reported immediately regardless
#   STAGE_VENV=0                       import from the scratch venv instead of node-local disk
#
# Success: the .out log ends with both models' summaries, and
#   data/results/smoke_small.jsonl and smoke_large.jsonl have 3 lines each.
#
#SBATCH -J router-smoke
#SBATCH -A cmsc848n-class
#SBATCH --partition=gpu
#SBATCH --gpus=a100:1
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH -o logs/router-smoke-%j.out
#SBATCH -e logs/router-smoke-%j.err
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=vpuranam@umd.edu

set -euo pipefail
source "${SCRATCH_DIR:=/scratch/zt1/project/cmsc848n/user/$USER}/risk-aware-router/scripts/zaratan/lib_vllm.sh"
zaratan_env
cd "$PROJECT_DIR"
mkdir -p logs data/results

SMALL_MODEL="Qwen/Qwen2.5-Coder-1.5B-Instruct"
LARGE_MODEL="Qwen/Qwen2.5-Coder-7B-Instruct"
PORT=8000

stage_venv
preflight "$SMALL_MODEL" "$LARGE_MODEL"

run_model() {
  local model="$1" config="$2" tag="$3"
  local out="data/results/smoke_${tag}.jsonl" logf="logs/vllm_${SLURM_JOB_ID}_${tag}.log"
  rm -f "$out"   # run_baseline appends; start each smoke from empty
  RESULT_FILES+=("$out")

  # shellcheck disable=SC2086  # VLLM_EXTRA_ARGS is intentionally word-split
  start_vllm - "$PORT" "$logf" "$model" ${VLLM_EXTRA_ARGS:-}
  wait_healthy "$VLLM_PID" "$PORT" "$logf" "${HEALTH_TIMEOUT_S:-1200}"

  log "=== baseline (3 problems) for $model ==="
  "$PY" -m router.cli.run_baseline --config "$config" --limit 3 --output "$out"
  log "$out: $(wc -l < "$out") records"

  stop_vllm "$VLLM_PID"
}

run_model "$SMALL_MODEL" configs/zaratan_small.yaml small
run_model "$LARGE_MODEL" configs/zaratan_large.yaml large

log "SMOKE OK: data/results/smoke_small.jsonl, data/results/smoke_large.jsonl"
