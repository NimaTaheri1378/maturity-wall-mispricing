#!/bin/bash
#SBATCH --job-name=mwm_smoke_pull
#SBATCH --partition=cgpu-redhat
#SBATCH --nodes=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:45:00
#SBATCH --output=logs/smoke_pull_%j.out
#SBATCH --error=logs/smoke_pull_%j.err

set -euo pipefail
ROOT="${MWM_ROOT:?set MWM_ROOT to the project root before sbatch}"
cd "$ROOT"
export MWM_ROOT="$ROOT"
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"
PY="${MWM_PYTHON:-python}"
"$PY" scripts/run_stage.py smoke_pull --root "$ROOT" --limit 1000
