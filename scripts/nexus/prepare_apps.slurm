#!/bin/bash
# Builds data/cache/apps/apps_prepared.jsonl from the raw APPS test split
# (router.cli.prepare_apps): CPU only, no GPU or model.
#
# Download the raw file on the login node first (compute nodes are offline):
#   mkdir -p data/cache/apps && curl -L -o data/cache/apps/test.jsonl \
#     https://huggingface.co/datasets/codeparrot/apps/resolve/main/test.jsonl
#
# Submit from the project dir:  sbatch scripts/nexus/prepare_apps.slurm
# Resumable: if it hits the time limit, submit it again.
#
#SBATCH -J apps-prep
#SBATCH --partition=class
#SBATCH --account=class
#SBATCH --qos=default
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH -o logs/apps-prep-%j.out
#SBATCH -e logs/apps-prep-%j.err

set -euo pipefail
# Slurm runs a spooled copy of this file, so find env.sh from the submit dir.
# shellcheck disable=SC1091
source "${SLURM_SUBMIT_DIR:-.}/scripts/nexus/env.sh"
_nexus_load_python
ROUTER_ROOT="${ROUTER_ROOT:-$(_nexus_default_root)}"
cd "$ROUTER_ROOT/risk-aware-router"

[[ -s data/cache/apps/test.jsonl ]] || { echo "data/cache/apps/test.jsonl missing: download it on the login node first"; exit 1; }

PYTHONPATH=src "$ROUTER_ROOT/venv/bin/python" -m router.cli.prepare_apps --workers "${SLURM_CPUS_PER_TASK:-4}"
wc -l data/cache/apps/apps_prepared.jsonl
