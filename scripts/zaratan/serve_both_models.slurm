#!/bin/bash
# Live routing experiment (proposal Step 4: load-aware routing under live
# traffic). Serves the small and large models CONCURRENTLY, one per A100,
# then runs router.cli.run_live_routing against them.
#
# Unlike run_baseline.slurm (1 GPU, models served one at a time), this
# needs both models live simultaneously: a routing decision picks
# small-vs-large per request, and "is the large model's queue below
# target" is only meaningful if that server is actually taking traffic.
#
# The router (risk predictor + per-group thresholds) is built INSIDE this
# job from whichever real 1.5B/7B results exist when it starts
# (LIVE_RECORDS; missing files are left out and logged), so it can be
# submitted before the MBPP baseline finishes and still use it if that
# finished first. Needs on Zaratan: data/results/zaratan_baseline.jsonl,
# data/cache/{HumanEval.jsonl.gz,mbpp.jsonl}, and either
# data/cache/group_classifier.joblib or the CodeContests parquet in data/raw.
#
# Tune without editing this file, e.g. a short pilot:
#   LIVE_ARGS="--patterns normal --policies always_large,group_threshold_load_aware --duration-s 120" \
#     sbatch scripts/zaratan/serve_both_models.slurm
# Default: 3 patterns x 4 policies x 300 s, ~1-1.5 h of the 3 h limit.
#
#SBATCH -J router-live
#SBATCH -A cmsc848n-class
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=a100:2   # both GPUs on ONE node: plain --gpus=a100:2 let Slurm split them across 2 nodes (job 24181068)
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH -o logs/router-live-%j.out
#SBATCH -e logs/router-live-%j.err
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=vpuranam@umd.edu

set -euo pipefail
source "${SCRATCH_DIR:=/scratch/zt1/project/cmsc848n/user/$USER}/risk-aware-router/scripts/zaratan/lib_vllm.sh"
zaratan_env   # env vars, modules, cleanup trap; see lib_vllm.sh
cd "$PROJECT_DIR"
mkdir -p logs

SMALL_MODEL="${SMALL_MODEL:-Qwen/Qwen2.5-Coder-1.5B-Instruct}"
LARGE_MODEL="${LARGE_MODEL:-Qwen/Qwen2.5-Coder-7B-Instruct}"
LIVE_RECORDS="${LIVE_RECORDS:-data/results/zaratan_baseline.jsonl,data/results/zaratan_mbpp_baseline.jsonl}"
SMALL_PORT=8000
LARGE_PORT=8001

stage_venv
build_router_artifacts "live_${SLURM_JOB_ID}" "$LIVE_RECORDS"   # CPU, seconds; fails fast before the GPUs spin up
preflight "$SMALL_MODEL" "$LARGE_MODEL"

# One server per GPU of this allocation. Use the indices Slurm actually
# gave us rather than assuming "0" and "1".
IFS=, read -r GPU_A GPU_B _ <<< "${CUDA_VISIBLE_DEVICES:?no GPUs visible}"
[[ -n "${GPU_B:-}" ]] || { echo "need 2 GPUs, CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES" >&2; exit 1; }

# shellcheck disable=SC2086  # VLLM_EXTRA_ARGS is intentionally word-split
start_vllm "$GPU_A" "$SMALL_PORT" "logs/vllm_${SLURM_JOB_ID}_small.log" "$SMALL_MODEL" ${VLLM_EXTRA_ARGS:-}
SMALL_PID=$VLLM_PID
# The large server uses priority scheduling, so required escalations are
# served ahead of optional ones (run_live_routing --use-server-priority).
# shellcheck disable=SC2086
start_vllm "$GPU_B" "$LARGE_PORT" "logs/vllm_${SLURM_JOB_ID}_large.log" "$LARGE_MODEL" \
    --scheduling-policy priority ${VLLM_EXTRA_ARGS:-}
LARGE_PID=$VLLM_PID

wait_healthy "$SMALL_PID" "$SMALL_PORT" "logs/vllm_${SLURM_JOB_ID}_small.log" "${HEALTH_TIMEOUT_S:-1200}"
wait_healthy "$LARGE_PID" "$LARGE_PORT" "logs/vllm_${SLURM_JOB_ID}_large.log" "${HEALTH_TIMEOUT_S:-1200}"
log "Both servers up: small=:${SMALL_PORT} large=:${LARGE_PORT}"

# shellcheck disable=SC2086  # LIVE_ARGS is intentionally word-split
"$PY" -m router.cli.run_live_routing \
    --config "${LIVE_CONFIG:-configs/zaratan_live.yaml}" \
    --benchmark humaneval+mbpp \
    --records "$ROUTER_RECORDS" \
    --group-classifier "$ROUTER_GC" \
    --risk-predictor "$ROUTER_RP" \
    --thresholds "$ROUTER_TH" \
    --use-server-priority \
    --output-dir "data/results/live_${SLURM_JOB_ID}" \
    ${LIVE_ARGS:-}

log "Done. Results in data/results/live_${SLURM_JOB_ID}/"
