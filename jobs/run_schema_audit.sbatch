#!/bin/bash
#SBATCH --job-name=mwm_schema_audit
#SBATCH --partition=cgpu-redhat
#SBATCH --nodes=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=logs/schema_audit_%j.out
#SBATCH --error=logs/schema_audit_%j.err

set -euo pipefail
ROOT="${MWM_ROOT:?set MWM_ROOT to the project root before sbatch}"
cd "$ROOT"
export MWM_ROOT="$ROOT"
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"
PY="${MWM_PYTHON:-python}"
"$PY" scripts/run_stage.py schema_audit --root "$ROOT"
