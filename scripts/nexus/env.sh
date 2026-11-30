# shellcheck shell=bash
# Nexus (UMIACS class cluster) environment for the router jobs. Reuses the
# Zaratan helpers (start_vllm, wait_healthy, stop_vllm, preflight, cleanup
# trap) from scripts/zaratan/lib_vllm.sh and swaps in Nexus paths/modules.
#
# Differences from Zaratan:
#   * no venv staging: torch imports in ~9 s on Nexus compute nodes, so the
#     job uses the venv in place (STAGE_VENV=0)
#   * module Python3/3.11.11 instead of python/3.10.10
#   * everything lives under ROUTER_ROOT (default: /fs/nexus-scratch/$USER/router
#     if that scratch dir exists, else ~/router; the 30 GB home quota is too
#     small for the venv + both models)

_nexus_default_root() {
  if [[ -d "/fs/nexus-scratch/$USER" ]]; then
    echo "/fs/nexus-scratch/$USER/router"
  else
    echo "$HOME/router"
  fi
}

_nexus_load_python() {
  set +u   # module init scripts reference unset variables
  if ! type module >/dev/null 2>&1; then
    # shellcheck disable=SC1091
    [[ -f /etc/profile.d/modules.sh ]] && source /etc/profile.d/modules.sh
  fi
  module load Python3/3.11.11
  set -u
  unset PYTHONPATH
}

# shellcheck disable=SC1091
source "$(dirname "${BASH_SOURCE[0]}")/../zaratan/lib_vllm.sh"

nexus_env() {
  ROUTER_ROOT="${ROUTER_ROOT:-$(_nexus_default_root)}"
  PROJECT_DIR="$ROUTER_ROOT/risk-aware-router"
  VENV_DIR="$ROUTER_ROOT/venv"
  VENV_TAR="/nonexistent"       # never staged on Nexus
  export STAGE_VENV=0

  export HF_HOME="$ROUTER_ROOT/hf_cache"
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
  export PYTHONUNBUFFERED=1

  LOCAL_ROOT="${TMPDIR:-/tmp}/router_${SLURM_JOB_ID:-$$}"
  mkdir -p "$LOCAL_ROOT"
  export XDG_CACHE_HOME="$LOCAL_ROOT/cache"
  export VLLM_CACHE_ROOT="$XDG_CACHE_HOME/vllm"
  export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
  export TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/inductor"

  _nexus_load_python

  trap _cleanup EXIT
  trap 'log "caught SIGTERM (scancel or time limit)"; exit 143' TERM
  trap 'exit 130' INT
}
