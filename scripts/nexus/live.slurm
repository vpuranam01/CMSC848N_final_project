#!/bin/bash
# Nexus test of the live routing experiment (scripts/zaratan/serve_both_models.slurm):
# both models served at the same time on ONE RTX A5000 (the class QoS allows
# one GPU per job; 0.5B + 1.5B fit in 24 GB with each server capped at ~40% of
# it), then router.cli.run_live_routing replays traffic against them. Zaratan
# gives each model its own A100; latencies here are not comparable to that.
# Default is a short pilot (one pattern, three policies, 60 s each) on the
# 0.5B/1.5B test pair, just to prove the code path before the 2xA100 run.
#
# Submit from the project dir:
#   sbatch scripts/nexus/live.slurm
#
# Knobs (environment variables at submit time):
#   SMALL_MODEL / LARGE_MODEL   default Qwen2.5-Coder 0.5B / 1.5B (the Nexus test pair)
#   LIVE_RECORDS   comma-separated baseline records for those models (default: the
#                  Nexus HumanEval + MBPP results in data/results)
#   TARGET_RISK    default 0.45 (the 0.5B fails 58%, so 0.2 is infeasible and
#                  every policy would just send everything to the large model)
#   LIVE_ARGS      default "--patterns normal --policies always_small,always_large,group_threshold_load_aware --duration-s 60"
#   VLLM_EXTRA_ARGS  default "--max-model-len 4096"
#   GPU_MEM_FRAC     per-server share of the GPU's memory, default 0.40
#
#SBATCH -J router-nexus-live
#SBATCH --partition=class
#SBATCH --account=class
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa5000:1
#SBATCH --cpus-per-task=4          # QoS default caps jobs at 4 CPUs
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --signal=TERM@120
#SBATCH -o logs/router-nexus-live-%j.out
#SBATCH -e logs/router-nexus-live-%j.err

set -euo pipefail
ENV_SH="$SLURM_SUBMIT_DIR/scripts/nexus/env.sh"
[[ -f "$ENV_SH" ]] || { echo "submit from the project dir (no $ENV_SH)" >&2; exit 1; }
# shellcheck disable=SC1090
source "$ENV_SH"
ROUTER_ROOT="${ROUTER_ROOT:-$(dirname "$SLURM_SUBMIT_DIR")}"
nexus_env
cd "$PROJECT_DIR"
mkdir -p logs data/results

SMALL_MODEL="${SMALL_MODEL:-Qwen/Qwen2.5-Coder-0.5B-Instruct}"
LARGE_MODEL="${LARGE_MODEL:-Qwen/Qwen2.5-Coder-1.5B-Instruct}"
R=data/results
LIVE_RECORDS="${LIVE_RECORDS:-$R/nexus_baseline_small_qwen2.5-coder-0.5b-instruct.jsonl,$R/nexus_baseline_large_qwen2.5-coder-1.5b-instruct.jsonl,$R/nexus_baseline_mbpp_small_qwen2.5-coder-0.5b-instruct.jsonl,$R/nexus_baseline_mbpp_large_qwen2.5-coder-1.5b-instruct.jsonl}"
export TARGET_RISK="${TARGET_RISK:-0.45}"
LIVE_ARGS="${LIVE_ARGS:---patterns normal --policies always_small,always_large,group_threshold_load_aware --duration-s 60}"
# nodes are shared: derive ports from the job id instead of 8000/8001
SMALL_PORT=$(( 20000 + SLURM_JOB_ID % 20000 ))
LARGE_PORT=$(( SMALL_PORT + 1 ))

nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
MEM="--gpu-memory-utilization ${GPU_MEM_FRAC:-0.40}"   # two servers share the GPU

stage_venv
build_router_artifacts "nexus_live_${SLURM_JOB_ID}" "$LIVE_RECORDS"   # CPU, seconds
preflight "$SMALL_MODEL" "$LARGE_MODEL"

CFG="$LOCAL_ROOT/live.yaml"
cat > "$CFG" <<EOF
models:
  - name: small
    model_id: $SMALL_MODEL
    base_url: "http://127.0.0.1:${SMALL_PORT}/v1"
    backend: openai_compatible
    max_tokens: 1024
    temperature: 0.0
    timeout_s: 600
  - name: large
    model_id: $LARGE_MODEL
    base_url: "http://127.0.0.1:${LARGE_PORT}/v1"
    backend: openai_compatible
    max_tokens: 1024
    temperature: 0.0
    timeout_s: 600
EOF

# shellcheck disable=SC2086  # VLLM_EXTRA_ARGS is intentionally word-split
start_vllm - "$SMALL_PORT" "logs/vllm_${SLURM_JOB_ID}_small.log" "$SMALL_MODEL" $MEM ${VLLM_EXTRA_ARGS:---max-model-len 4096}
SMALL_PID=$VLLM_PID
# start the second server only once the first has claimed its memory, so
# vLLM's free-memory check doesn't race between the two
wait_healthy "$SMALL_PID" "$SMALL_PORT" "logs/vllm_${SLURM_JOB_ID}_small.log" "${HEALTH_TIMEOUT_S:-900}"
# shellcheck disable=SC2086
start_vllm - "$LARGE_PORT" "logs/vllm_${SLURM_JOB_ID}_large.log" "$LARGE_MODEL" \
    --scheduling-policy priority $MEM ${VLLM_EXTRA_ARGS:---max-model-len 4096}
LARGE_PID=$VLLM_PID

wait_healthy "$LARGE_PID" "$LARGE_PORT" "logs/vllm_${SLURM_JOB_ID}_large.log" "${HEALTH_TIMEOUT_S:-900}"
log "Both servers up: small=:${SMALL_PORT} large=:${LARGE_PORT}"

# shellcheck disable=SC2086  # LIVE_ARGS is intentionally word-split
"$PY" -m router.cli.run_live_routing \
    --config "$CFG" \
    --benchmark humaneval+mbpp \
    --records "$ROUTER_RECORDS" \
    --group-classifier "$ROUTER_GC" \
    --risk-predictor "$ROUTER_RP" \
    --thresholds "$ROUTER_TH" \
    --use-server-priority \
    --output-dir "data/results/nexus_live_${SLURM_JOB_ID}" \
    $LIVE_ARGS

log "NEXUS live OK: results in data/results/nexus_live_${SLURM_JOB_ID}/"
