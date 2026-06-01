#!/usr/bin/env bash
set -euo pipefail

STAGE="${1:?stage required}"
MODE="${2:-full}"

ROOT="${MWM_ROOT:?set MWM_ROOT to the project root}"
PY="${MWM_PYTHON:-python}"

cd "$ROOT"
export MWM_ROOT="$ROOT"
export PYTHONPATH="$ROOT/src"
export PYTHONUNBUFFERED=1

"$PY" scripts/run_stage.py "$STAGE" --root "$ROOT" --mode "$MODE" \
  > "logs/${STAGE}_${MODE}.out" \
  2> "logs/${STAGE}_${MODE}.err"
