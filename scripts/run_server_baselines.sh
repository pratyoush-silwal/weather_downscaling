#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
ROOT="$PWD/runs/server_rectangle/baseline_jobs"
mkdir -p "$ROOT"
trap 'code=$?; printf "exit=%s time=%s\n" "$code" "$(date -Is)" > "$ROOT/status.txt"' EXIT
for model in interpolation mlp xgboost; do
    out="$ROOT/results/$model"
    if [[ -f "$out/metrics.json" ]]; then
        echo "Skipping completed $model"
        continue
    fi
    if [[ -d "$out" ]] && [[ -n "$(ls -A "$out")" ]]; then
        echo "Incomplete $out exists; preserve and inspect it before restarting" >&2
        exit 1
    fi
    printf 'running %s %s\n' "$model" "$(date -Is)" > "$ROOT/status.txt"
    .venv/bin/python -B src/training/train_baseline.py --config runs/server_rectangle/config.yaml \
        --model "$model" --device cpu --output-dir "$ROOT/results"
done
