#!/bin/bash
# Small-model failure signals (router.cli.extract_model_signals) on one Nexus
# RTX A5000: one forward pass per problem over the 1.5B's own Zaratan answers.
# No vLLM, no generation. Output is analysed on a CPU with
# router.cli.analyze_combined, analyze_routing --signals or analyze_apps --signals.
#
# Submit from the project dir:
#   smoke:  LIMIT=5 sbatch --time=00:15:00 scripts/nexus/signals.slurm
#   full:   sbatch scripts/nexus/signals.slurm
#
# Needs the Zaratan small-model records in data/results/zaratan/ (rsync them
# from the Mac) and Qwen2.5-Coder-1.5B-Instruct in the Nexus HF cache.
#
#SBATCH -J router-signals
#SBATCH --partition=class
#SBATCH --account=class
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa5000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --signal=TERM@120
#SBATCH -o logs/router-signals-%j.out
#SBATCH -e logs/router-signals-%j.err

set -euo pipefail
ENV_SH="$SLURM_SUBMIT_DIR/scripts/nexus/env.sh"
[[ -f "$ENV_SH" ]] || { echo "submit from the project dir (no $ENV_SH)" >&2; exit 1; }
# shellcheck disable=SC1090
source "$ENV_SH"
ROUTER_ROOT="${ROUTER_ROOT:-$(dirname "$SLURM_SUBMIT_DIR")}"
nexus_env
cd "$PROJECT_DIR"
mkdir -p logs data/results

MODEL="${MODEL:-Qwen/Qwen2.5-Coder-1.5B-Instruct}"
R=data/results/zaratan
RECORDS="${RECORDS:-$R/zaratan_baseline_small.jsonl,$R/zaratan_mbpp_baseline_small.jsonl}"
KIND=signals; [[ -n "${LIMIT:-}" ]] && KIND=signals_smoke
OUT="data/results/${KIND}_${SLURM_JOB_ID}.npz"

nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
stage_venv
"$PY" -m router.cli.extract_model_signals \
    --records "$RECORDS" --model "$MODEL" --out "$OUT" ${LIMIT:+--limit "$LIMIT"}
log "signals OK: $OUT"
