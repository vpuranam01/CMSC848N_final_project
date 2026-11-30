#!/bin/bash
# CPU-only probe (no GPU queue, no GPU hours). Runs on a compute node and
# measures:
#   1. how long `import torch` and the vLLM CLI import take straight from
#      the scratch venv (what the failed smoke job 23998025 went through),
#   2. how long staging the venv tarball onto node-local disk takes, and the
#      same imports from there,
#   3. whether the model files are complete offline.
# This answers "was the 10-minute /health timeout just slow imports from
# scratch?" without waiting a day for an A100.
#
# Local-disk timing only (a few minutes):
#   SKIP_SCRATCH=1 SCRATCH_DIR=... sbatch --time=00:20:00 scripts/zaratan/import_probe.slurm
#
#   SCRATCH_DIR=/scratch/zt1/project/cmsc848n/user/vpuranam sbatch scripts/zaratan/import_probe.slurm
#
#SBATCH -J router-probe
#SBATCH -A cmsc848n-class
#SBATCH --partition=standard
#SBATCH --time=00:45:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH -o logs/router-probe-%j.out
#SBATCH -e logs/router-probe-%j.err

set -euo pipefail
source "${SCRATCH_DIR:=/scratch/zt1/project/cmsc848n/user/$USER}/risk-aware-router/scripts/zaratan/lib_vllm.sh"
zaratan_env
cd "$PROJECT_DIR"

IMPORT_TEST='
import time
t = time.monotonic()
import torch
a = time.monotonic() - t
from vllm.entrypoints.cli.main import main
b = time.monotonic() - t
import vllm
print(f"import torch {a:.1f}s | +vllm CLI {b - a:.1f}s | total {b:.1f}s | vllm {vllm.__version__} torch {torch.__version__}", flush=True)
'

log "host $(hostname), load: $(cut -d" " -f1-3 /proc/loadavg)"
if [[ "${SKIP_SCRATCH:-0}" == 1 ]]; then
  log "SKIP_SCRATCH=1: skipping the scratch-venv timings"
else
  log "--- 1. imports from SCRATCH venv (cold) ---"
  timeout 1200 "$VENV_DIR/bin/python" -c "$IMPORT_TEST" || log "scratch import FAILED/TIMED OUT (status $?)"
  log "--- 1b. again (warm client cache) ---"
  timeout 1200 "$VENV_DIR/bin/python" -c "$IMPORT_TEST" || log "scratch import FAILED/TIMED OUT (status $?)"
fi

log "--- 2. staging to node-local disk ---"
stage_venv
if [[ "$PY" != "$VENV_DIR/bin/python" ]]; then
  timeout 1200 "$PY" -c "$IMPORT_TEST" || log "local import FAILED/TIMED OUT (status $?)"
fi

log "--- 3. model files ---"
REQUIRE_CUDA=0 preflight Qwen/Qwen2.5-Coder-1.5B-Instruct Qwen/Qwen2.5-Coder-7B-Instruct
log "probe done"
