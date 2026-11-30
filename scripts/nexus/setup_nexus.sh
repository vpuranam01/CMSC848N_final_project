#!/bin/bash
# One-time setup on a Nexus LOGIN node (run it inside tmux; the pip install
# takes a while). Run it from the project dir after rsyncing the code:
#
#   cd $ROUTER_ROOT/risk-aware-router && bash scripts/nexus/setup_nexus.sh
#
# Creates under ROUTER_ROOT: venv/ (~10 GB, vLLM 0.11.2 + torch 2.9),
# hf_cache/ (~18 GB: Qwen2.5-Coder 1.5B + 7B), and pre-caches HumanEval.
# Safe to re-run: pip and the HF download skip what is already there.

set -euo pipefail
# shellcheck disable=SC1091
source "$(dirname "$0")/env.sh"

ROUTER_ROOT="${ROUTER_ROOT:-$(_nexus_default_root)}"
PROJECT_DIR="$ROUTER_ROOT/risk-aware-router"
VENV_DIR="$ROUTER_ROOT/venv"
export HF_HOME="$ROUTER_ROOT/hf_cache"
MODELS=("${SMALL_MODEL:-Qwen/Qwen2.5-Coder-1.5B-Instruct}" "${LARGE_MODEL:-Qwen/Qwen2.5-Coder-7B-Instruct}")

[[ -f "$PROJECT_DIR/pyproject.toml" ]] || { echo "no code at $PROJECT_DIR; rsync it there first" >&2; exit 1; }
if [[ "$ROUTER_ROOT" == "$HOME"/* ]]; then
  echo "NOTE: ROUTER_ROOT is in your home dir (30 GB quota). The venv is ~10 GB; models: 0.5B ~1 GB, 1.5B ~3 GB, 7B ~15 GB." >&2
  du -sh "$HOME" 2>/dev/null >&2 || true
fi

_nexus_load_python
cd "$PROJECT_DIR"
mkdir -p logs data/results data/cache "$HF_HOME"

if [[ ! -x "$VENV_DIR/bin/python" ]]; then
  python3 -m venv "$VENV_DIR"
fi
PY="$VENV_DIR/bin/python"
"$PY" -m pip install --no-cache-dir --upgrade pip
"$PY" -m pip install --no-cache-dir -e "$PROJECT_DIR[dev]" vllm==0.11.2

echo "== Pre-caching HumanEval + MBPP =="
"$PY" -c "from router.data import load_problems; print(len(load_problems('humaneval+mbpp', cache_dir='data/cache')), 'problems')"

echo "== Downloading model weights into $HF_HOME =="
for m in "${MODELS[@]}"; do
  "$PY" -c "import sys; from huggingface_hub import snapshot_download; print(snapshot_download(sys.argv[1]))" "$m"
done
"$PY" scripts/zaratan/check_models.py "${MODELS[@]}"

echo "== Disk usage =="
du -sh "$VENV_DIR" "$HF_HOME" 2>/dev/null || true
echo "Setup complete. Next (from $PROJECT_DIR):"
echo "  LIMIT=3 SMALL_MODEL=${MODELS[0]} LARGE_MODEL=${MODELS[1]} sbatch --time=00:30:00 scripts/nexus/baseline.slurm"
