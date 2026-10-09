#!/bin/bash
# FOR LATER (proposal Step 4: load-aware routing under live traffic) --
# do NOT submit this until the traffic-simulation / router client exists
# (router.cli.run_baseline alone has no use for 2 concurrent servers).
# Submitting it before that client exists would just idle two A100s on a
# shared class allocation, which the usage rules explicitly warn against.
#
# Unlike run_baseline.slurm (1 GPU, models served one at a time), the
# routing experiments in Step 4 need both models live *simultaneously*:
# a routing decision picks small-vs-large per request, and "is the
# large-model GPU's queue below target" is only a meaningful signal if
# that GPU is actually serving traffic concurrently with the small model.
#
#SBATCH -J router-live-serve
#SBATCH -A cmsc848n-class
#SBATCH --partition=gpu
#SBATCH --gpus=a100:2
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH -o logs/router-live-%j.out
#SBATCH -e logs/router-live-%j.err

set -euo pipefail

SCRATCH_DIR="${SCRATCH_DIR:?set SCRATCH_DIR to your scratch path, matching setup_login_node.sh}"
PROJECT_DIR="$SCRATCH_DIR/risk-aware-router"
VENV_DIR="$SCRATCH_DIR/venvs/router"
export HF_HOME="$SCRATCH_DIR/hf_cache"
export XDG_CACHE_HOME="$SCRATCH_DIR/cache"
export HF_HUB_OFFLINE=1

module purge
module load python   # <-- confirm the right module/version for Zaratan
module load cuda      # <-- confirm the right module/version for Zaratan

# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"
cd "$PROJECT_DIR"
mkdir -p logs

SMALL_MODEL="Qwen/Qwen2.5-Coder-1.5B-Instruct"
LARGE_MODEL="Qwen/Qwen2.5-Coder-7B-Instruct"
SMALL_PORT=8000
LARGE_PORT=8001

wait_for_server() {
  local port="$1"
  for _ in $(seq 1 60); do
    if curl -sf "http://127.0.0.1:${port}/health" >/dev/null 2>&1; then
      return 0
    fi
    sleep 5
  done
  echo "server on port ${port} did not become healthy within 5 minutes" >&2
  return 1
}

# Pin each server to its own GPU within this 2-GPU allocation.
CUDA_VISIBLE_DEVICES=0 vllm serve "$SMALL_MODEL" --port "$SMALL_PORT" --api-key EMPTY \
    > "logs/vllm_${SLURM_JOB_ID}_small.log" 2>&1 &
SMALL_PID=$!

CUDA_VISIBLE_DEVICES=1 vllm serve "$LARGE_MODEL" --port "$LARGE_PORT" --api-key EMPTY \
    > "logs/vllm_${SLURM_JOB_ID}_large.log" 2>&1 &
LARGE_PID=$!

cleanup() {
  kill "$SMALL_PID" "$LARGE_PID" 2>/dev/null || true
  wait "$SMALL_PID" "$LARGE_PID" 2>/dev/null || true
}
trap cleanup EXIT

wait_for_server "$SMALL_PORT"
wait_for_server "$LARGE_PORT"

echo "Both servers up: small=http://127.0.0.1:${SMALL_PORT}/v1 large=http://127.0.0.1:${LARGE_PORT}/v1"

# TODO (Step 4, not built yet): invoke the live-traffic router/simulation
# client here, e.g.:
#   python -m router.cli.run_live_routing --config configs/zaratan_live.yaml
# which will need a RunConfig with both models' base_urls, the calibrated
# per-group thresholds (Step 3), and the traffic pattern (low/normal/bursty).
echo "No router client wired up yet -- exiting so the GPUs aren't held idle."
