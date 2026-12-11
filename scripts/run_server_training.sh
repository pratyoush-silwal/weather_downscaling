#!/usr/bin/env bash
# Run from the repository root inside tmux; stop rather than train on failed preparation.
set -euo pipefail
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg OMP_NUM_THREADS=4
export MPLCONFIGDIR="$PWD/runs/server_rectangle/matplotlib"
PY="$PWD/.venv/bin/python"
ROOT="$PWD/runs/server_rectangle"
mkdir -p "$ROOT"
trap 'code=$?; printf "exit=%s time=%s\n" "$code" "$(date -Is)" > "$ROOT/status.txt"' EXIT
printf 'testing %s\n' "$(date -Is)" > "$ROOT/status.txt"
"$PY" -B -m unittest discover -s tests
"$PY" -B src/data/build_graph.py
"$PY" - <<'PY'
from pathlib import Path
import yaml, torch
from src.models import build_pignn_from_config
cfg = yaml.safe_load(Path('configs/default.yaml').read_text())
assert torch.cuda.is_available(), 'CUDA unavailable; refusing CPU fallback'
cfg['training'].update(device='cuda', recovery_steps=1000,
                       checkpoint_dir='runs/server_rectangle/checkpoints')
path = Path('runs/server_rectangle/config.yaml')
if path.exists():
    assert yaml.safe_load(path.read_text()) == cfg, 'Existing server config differs'
else:
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
g = torch.load(cfg['paths']['graph_output'], weights_only=False)
model = build_pignn_from_config(cfg['model']).cuda()
x = g['x_raw'].cuda()
x[:, 0] = 280.; x[:, 1] = .005; x[:, 4] = 55000.; x[:, 5] = .001
p = model(x, g['edge_index'].cuda(), g['edge_attr'].cuda())
assert torch.isfinite(p).all() and (p[:, 1] >= 0).all()
p.square().mean().backward()
assert all(torch.isfinite(v.grad).all() for v in model.parameters() if v.grad is not None)
torch.cuda.synchronize()
print('Full-graph CUDA smoke passed:', torch.cuda.get_device_name(),
      'peak allocated GB:', torch.cuda.max_memory_allocated()/1e9)
PY
printf 'preprocessing %s\n' "$(date -Is)" > "$ROOT/status.txt"
"$PY" -B src/data/preprocess_era5.py --config "$ROOT/config.yaml"
"$PY" -B src/data/preprocess_era5land.py --config "$ROOT/config.yaml"
"$PY" -B src/data/build_targets.py --config "$ROOT/config.yaml"
printf 'training %s\n' "$(date -Is)" > "$ROOT/status.txt"
ARGS=()
if [[ -f "$ROOT/checkpoints/last.pt" ]]; then ARGS+=(--resume); fi
"$PY" -B src/training/train.py --config "$ROOT/config.yaml" "${ARGS[@]}"
