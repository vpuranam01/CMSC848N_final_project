#!/bin/bash
# HumanEval baseline on one Nexus RTX A5000 (24 GB): serves the small model,
# runs it, stops it, then the same for the large model. Same pipeline as
# scripts/zaratan/run_baseline.slurm.
#
# Submit from the project dir (logs/ must exist there):
#   smoke (3 problems):  LIMIT=3 sbatch --time=00:30:00 scripts/nexus/baseline.slurm
#   full (164):          sbatch scripts/nexus/baseline.slurm
#   MBPP (960):          BENCHMARK=mbpp sbatch scripts/nexus/baseline.slurm
#   one model only:      MODELS=large sbatch scripts/nexus/baseline.slurm
#
# Output: data/results/nexus_{smoke,baseline}_<benchmark>_{small,large}_<model>.jsonl, one file
# per model so a timeout in the large run doesn't cost the small results.
#
# Knobs (environment variables at submit time):
#   BENCHMARK            humaneval (default), mbpp, mbpp_plus, or humaneval+mbpp
#   LIMIT=N              only the first N problems (smoke mode)
#   MODELS="small large" which models to run
#   SMALL_MODEL / LARGE_MODEL  HF ids for each slot (default Qwen2.5-Coder 1.5B / 7B)
#   VLLM_EXTRA_ARGS      default "--max-model-len 4096"; add --enforce-eager for faster startup
#   HEALTH_TIMEOUT_S     per-model startup budget (default 900)
#   ALLOW_ANY_GPU=1      skip the A5000 check (latencies are only comparable within one GPU type)
#   ROUTER_ROOT          default /fs/nexus-scratch/$USER/router, else ~/router
#
#SBATCH -J router-nexus
#SBATCH --partition=class
#SBATCH --account=class
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa5000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --signal=TERM@120
#SBATCH -o logs/router-nexus-%j.out
#SBATCH -e logs/router-nexus-%j.err

set -euo pipefail
ENV_SH="$SLURM_SUBMIT_DIR/scripts/nexus/env.sh"
[[ -f "$ENV_SH" ]] || { echo "submit from the project dir (no $ENV_SH)" >&2; exit 1; }
# shellcheck disable=SC1090
source "$ENV_SH"
ROUTER_ROOT="${ROUTER_ROOT:-$(dirname "$SLURM_SUBMIT_DIR")}"
nexus_env
cd "$PROJECT_DIR"
mkdir -p logs data/results

GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
case "$GPU" in
  *A5000*) ;;
  *) if [[ "${ALLOW_ANY_GPU:-0}" != 1 ]]; then log "expected an RTX A5000, got '$GPU'; set ALLOW_ANY_GPU=1 to run anyway"; exit 1; fi ;;
esac

declare -A MODEL_ID=([small]="${SMALL_MODEL:-Qwen/Qwen2.5-Coder-1.5B-Instruct}" [large]="${LARGE_MODEL:-Qwen/Qwen2.5-Coder-7B-Instruct}")
declare -A CONFIG=([small]=configs/zaratan_small.yaml [large]=configs/zaratan_large.yaml)
read -r -a RUN <<< "${MODELS:-small large}"
KIND=baseline; [[ -n "${LIMIT:-}" ]] && KIND=smoke
BENCHMARK="${BENCHMARK:-humaneval}"
BENCH_TAG="${BENCHMARK//+/_}"
PORT=$(( 20000 + SLURM_JOB_ID % 20000 ))   # nodes are shared: avoid a fixed port

stage_venv
for tag in "${RUN[@]}"; do
  [[ -n "${MODEL_ID[$tag]:-}" ]] || { log "unknown model tag '$tag' (use small/large)"; exit 1; }
done
# check only the models this job will run (e.g. MODELS=small needs no 7B)
preflight $(for tag in "${RUN[@]}"; do echo "${MODEL_ID[$tag]}"; done)

run_model() {
  local tag="$1" model="${MODEL_ID[$1]}" config="${CONFIG[$1]}"
  local short; short=$(basename "$model" | tr '[:upper:]' '[:lower:]')
  local out="data/results/nexus_${KIND}_${BENCH_TAG}_${tag}_${short}.jsonl" logf="logs/vllm_${SLURM_JOB_ID}_${tag}.log"
  local cfg="$LOCAL_ROOT/${tag}.yaml"
  sed -e "s#http://127.0.0.1:8000/v1#http://127.0.0.1:${PORT}/v1#" \
      -e "s#^\( *model_id: \).*#\1${model}#" "$config" > "$cfg"
  grep -q "127.0.0.1:${PORT}/v1" "$cfg" && grep -q "model_id: ${model}\$" "$cfg" \
    || { log "could not set port/model in $config"; cat "$cfg"; exit 1; }
  # run_baseline APPENDS: start from an empty file, keeping any earlier one
  if [[ -s "$out" ]]; then
    mv "$out" "${out%.jsonl}.before_${SLURM_JOB_ID}.jsonl"
    log "moved existing $out aside"
  fi

  # shellcheck disable=SC2086  # VLLM_EXTRA_ARGS is intentionally word-split
  start_vllm - "$PORT" "$logf" "$model" ${VLLM_EXTRA_ARGS:---max-model-len 4096}
  wait_healthy "$VLLM_PID" "$PORT" "$logf" "${HEALTH_TIMEOUT_S:-900}"

  log "=== $KIND ($BENCHMARK) for $model ==="
  "$PY" -m router.cli.run_baseline --config "$cfg" --benchmark "$BENCHMARK" --output "$out" ${LIMIT:+--limit "$LIMIT"}
  log "$out: $(wc -l < "$out") records"

  stop_vllm "$VLLM_PID"
}

for tag in "${RUN[@]}"; do
  [[ -n "${MODEL_ID[$tag]:-}" ]] || { log "unknown model tag '$tag' (use small/large)"; exit 1; }
  run_model "$tag"
done

log "NEXUS $KIND ($BENCHMARK) OK on $GPU"
