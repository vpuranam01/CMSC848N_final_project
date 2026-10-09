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
#SBATCH --time=04:00:00          # MIDTERM_REPORT.md's own estimate is ~2-3.5h worst case (generation +
                                  # model-load overhead for both models); this adds margin above that,
                                  # not a tight bound -- lower it once a real run's actual time is known
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH -o logs/router-baseline-%j.out
#SBATCH -e logs/router-baseline-%j.err

set -euo pipefail

SCRATCH_DIR="${SCRATCH_DIR:?set SCRATCH_DIR to your scratch path, matching setup_login_node.sh}"
PROJECT_DIR="$SCRATCH_DIR/risk-aware-router"
VENV_DIR="$SCRATCH_DIR/venvs/router"
export HF_HOME="$SCRATCH_DIR/hf_cache"
export XDG_CACHE_HOME="$SCRATCH_DIR/cache"
export HF_HUB_OFFLINE=1   # compute nodes have no internet -- fail loudly instead of hanging on a fetch

module purge
module load python   # <-- confirm the right module/version for Zaratan
module load cuda      # <-- confirm the right module/version for Zaratan

# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"
cd "$PROJECT_DIR"
mkdir -p logs

HOST=127.0.0.1
PORT=8000

wait_for_server() {
  # 10 minutes: a 7B model's first load (weights already cached locally by
  # setup_login_node.sh, but still need to move into GPU memory + vLLM's
  # own startup/compilation) can take several minutes; 5 minutes was too
  # tight a margin for that, not for genuine failures.
  for _ in $(seq 1 120); do
    if curl -sf "http://${HOST}:${PORT}/health" >/dev/null 2>&1; then
      return 0
    fi
    sleep 5
  done
  echo "vLLM server did not become healthy within 10 minutes" >&2
  return 1
}

run_model() {
  local model_id="$1" config="$2"
  local log_tag
  log_tag="$(basename "$model_id")"

  echo "=== serving ${model_id} on port ${PORT} ==="
  vllm serve "$model_id" --port "$PORT" --api-key EMPTY \
      > "logs/vllm_${SLURM_JOB_ID}_${log_tag}.log" 2>&1 &
  local server_pid=$!

  if ! wait_for_server; then
    kill "$server_pid" 2>/dev/null || true
    return 1
  fi

  echo "=== running baseline for ${model_id} ==="
  python -m router.cli.run_baseline --config "$config"

  kill "$server_pid"
  wait "$server_pid" 2>/dev/null || true
  echo "=== stopped server for ${model_id} ==="
}

run_model "Qwen/Qwen2.5-Coder-1.5B-Instruct" "configs/zaratan_small.yaml"
run_model "Qwen/Qwen2.5-Coder-7B-Instruct"  "configs/zaratan_large.yaml"

echo "Done. Results appended to data/results/zaratan_baseline.jsonl"
