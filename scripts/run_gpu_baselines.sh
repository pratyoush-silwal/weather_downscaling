#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
ROOT=runs/server_rectangle/gpu_baselines
mkdir -p "$ROOT"
trap 'echo "exit=$? $(date -Is)" > "$ROOT/status.txt"' EXIT
.venv/bin/python - <<'PY'
from pathlib import Path
import torch, yaml
assert torch.cuda.is_available()
root = Path('runs/server_rectangle/gpu_baselines')
cfg = yaml.safe_load(Path('runs/server_rectangle/config.yaml').read_text())
cfg['training'].update(device='cuda', checkpoint_dir=str(root / 'vanilla_gnn'))
cfg['baselines']['output_dir'] = str(root / 'results')
cfg['baselines']['xgboost']['device'] = 'cuda'
cfg['loss']['weights'].update(data=1., lapse_rate=0., divergence=0.)
path = root / 'config.yaml'
assert not path.exists(), 'Use a fresh output directory'
path.write_text(yaml.safe_dump(cfg, sort_keys=False))
PY
echo mlp > "$ROOT/status.txt"
.venv/bin/python -B src/training/train_baseline.py --config "$ROOT/config.yaml" --model mlp --device cuda
echo vanilla_gnn > "$ROOT/status.txt"
.venv/bin/python -B src/training/train.py --config "$ROOT/config.yaml" --device cuda
echo xgboost > "$ROOT/status.txt"
.venv/bin/python -B src/training/train_baseline.py --config "$ROOT/config.yaml" --model xgboost --device cuda
