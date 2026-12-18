"""Predict hourly fields from preprocessed graph inputs without target files."""
import argparse
import json
import os
import pickle
import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data.contracts import TARGET_NAMES, TARGET_UNITS
from src.data.dataset import WeatherGraphDataset
from src.models import build_mlp_baseline_from_config, build_pignn_from_config
from src.training.train import load_config, resolve_device, resolve_path
from src.training.train_baseline import InterpolationWrapper


def load_predictor(kind, artifact, config, dataset, device):
    if kind in ("pignn", "vanilla_gnn"):
        checkpoint = torch.load(artifact, map_location="cpu", weights_only=False)
        identity = checkpoint["graph_id"]
        model = build_pignn_from_config(checkpoint["config"]["model"])
        model.load_state_dict(checkpoint["model_state"])
    elif kind == "interpolation":
        identity = dataset.graph_id
        model = InterpolationWrapper(config["baselines"]["interpolation"]["coarse_feature_indices"])
    else:
        identity = json.loads((artifact.parent / "metrics.json").read_text())["graph_id"]
        if kind == "mlp":
            saved = load_config(artifact.parent / "config.yaml")
            model = build_mlp_baseline_from_config(saved["baselines"]["mlp"])
            model.load_state_dict(torch.load(artifact, map_location="cpu", weights_only=True))
    if identity != dataset.graph_id:
        raise ValueError("Training artifact graph does not match input graph")
    if kind == "xgboost":
        with artifact.open("rb") as stream:
            estimator = pickle.load(stream)
        for regressor in estimator.estimators_:
            regressor.set_params(device=str(device))
        def predict(x):
            rows = x.reshape(-1, x.shape[-1]).numpy()
            return torch.from_numpy(estimator.predict(rows)).reshape(*x.shape[:-1], 4)
        return predict
    model.to(device).eval()
    if kind in ("pignn", "vanilla_gnn"):
        edges, attrs = dataset.edge_index.to(device), dataset.edge_attr.to(device)
        return lambda x: model(x.to(device), edges, attrs)
    return lambda x: model(x.to(device))


@torch.inference_mode()
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["pignn", "vanilla_gnn", "interpolation", "mlp", "xgboost"])
    parser.add_argument("--artifact", help="Trusted training artifact: best.pt, model.pt or model.pkl")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--graph")
    parser.add_argument("--dynamic-dir")
    parser.add_argument("--months", required=True, nargs="+", metavar="YYYYMM")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--device")
    args = parser.parse_args(argv)
    if bool(args.artifact) != (args.model != "interpolation"):
        parser.error("provide --artifact for learned models only")
    if args.batch_size < 1 or len(set(args.months)) != len(args.months):
        parser.error("batch size must be positive and months unique")
    for month in args.months:
        if len(month) != 6 or not month.isdigit() or not 1 <= int(month[4:]) <= 12 or int(month[:4]) == 0:
            parser.error(f"invalid YYYYMM: {month}")
    cfg = load_config(args.config)
    graph = resolve_path(args.graph or cfg["paths"]["graph_output"])
    source = resolve_path(args.dynamic_dir or cfg["era5"]["processed_output_dir"])
    root = resolve_path(args.output_dir)
    root.mkdir(parents=True, exist_ok=True)
    artifact = resolve_path(args.artifact) if args.artifact else None
    device = resolve_device(args.device or cfg["training"]["device"])
    predict = None
    for month in sorted(args.months):
        path = root / f"{args.model}_{month}.pt"
        if path.exists():
            raise FileExistsError(path)
        data = WeatherGraphDataset(graph, source / f"era5_dynamic_{month}.pt")
        if predict is None:
            predict = load_predictor(args.model, artifact, cfg, data, device)
            identity = data.graph_id
        if data.graph_id != identity:
            raise ValueError("Graph changed between months")
        output = torch.empty(len(data), len(data.pos), 4)
        times = []
        for start in range(0, len(data), args.batch_size):
            samples = [data[i] for i in range(start, min(start + args.batch_size, len(data)))]
            x = torch.stack([s["x"] for s in samples])
            if not torch.isfinite(x).all():
                raise ValueError(f"Non-finite input at batch starting {samples[0]['timestamp']}")
            pred = predict(x).cpu()
            if pred.shape != (*x.shape[:-1], 4) or not torch.isfinite(pred).all():
                raise ValueError(f"Invalid prediction at batch starting {samples[0]['timestamp']}")
            output[start:start + len(samples)] = pred
            times.extend(str(s["timestamp"]) for s in samples)
        with tempfile.NamedTemporaryFile(dir=root) as tmp:
            torch.save(dict(prediction=output, timestamps=times, pos=data.pos,
                            in_region_mask=data.in_region_mask, target_names=TARGET_NAMES,
                            units=TARGET_UNITS, graph_id=identity, model=args.model,
                            precipitation_interval="1h ending at timestamp",
                            artifact=str(artifact) if artifact else None), tmp)
            tmp.flush()
            os.link(tmp.name, path)
        print(f"Wrote {path}: {tuple(output.shape)}")
        del output


if __name__ == "__main__":
    main()
