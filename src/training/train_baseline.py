"""Train or evaluate simple baselines against the same monthly tensors."""

from __future__ import annotations

import argparse
import json
import pickle
import random
from pathlib import Path
import sys

import torch
import yaml
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data.dataset import WeatherGraphDataset, MonthlySampler
from src.models import build_mlp_baseline_from_config
from src.training.metrics import StreamingMetrics, normalized_score
from src.training.train import collate_samples, default_split_months, load_config, paired_month_files, resolve_device, resolve_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run interpolation, MLP, or XGBoost baselines.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--model", choices=["interpolation", "mlp", "xgboost"], required=True)
    parser.add_argument("--dynamic-dir", default=None)
    parser.add_argument("--target-dir", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--train-months", nargs="*", default=None)
    parser.add_argument("--val-months", nargs="*", default=None)
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def build_month_datasets(config: dict, dynamic_dir: Path, target_dir: Path, train_months: list[str] | None, val_months: list[str] | None):
    graph_path = resolve_path(config["paths"]["graph_output"])
    month_files = paired_month_files(dynamic_dir, target_dir)
    if not month_files:
        raise ValueError("No paired dynamic/target monthly tensors found")
    months = [month for month, _, _ in month_files]
    if train_months is None:
        train_months, val_months, test_months = default_split_months(config, months)
    else:
        test_months = [month for month in months if month not in set(train_months) | set(val_months or [])]
    train_pairs = [(d, t) for month, d, t in month_files if month in train_months]
    val_pairs = [(d, t) for month, d, t in month_files if month in (val_months or [])]
    from src.training.train import validate_months
    validate_months(months, train_months, val_months or [], test_months)
    if not val_pairs:
        raise ValueError("A held-out validation split is required")
    train_dataset = WeatherGraphDataset(graph_path, [d for d, _ in train_pairs], [t for _, t in train_pairs])
    val_dataset = WeatherGraphDataset(graph_path, [d for d, _ in val_pairs], [t for _, t in val_pairs]) if val_pairs else None
    test_dataset = None  # Test is evaluated explicitly by the comparison entry point.
    return train_dataset, val_dataset, test_dataset, train_months, val_months or [], test_months


def evaluate_model(model: nn.Module, dataset: WeatherGraphDataset, device: torch.device) -> dict[str, float]:
    loader = DataLoader(dataset, batch_size=16, shuffle=False, num_workers=0, collate_fn=collate_samples)
    model.eval()
    accumulator = StreamingMetrics()
    with torch.no_grad():
        for batch in loader:
            x = batch["x"].to(device)
            accumulator.update(model(x), batch["y"].to(device), dataset.in_region_mask)
    return accumulator.compute()


def evaluate_xgboost_model(model, dataset: WeatherGraphDataset) -> dict[str, float]:
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0, collate_fn=collate_samples)
    accumulator = StreamingMetrics()
    for batch in loader:
        x = batch["x"].reshape(-1, batch["x"].shape[-1]).numpy()
        y = batch["y"]
        pred = torch.from_numpy(model.predict(x)).reshape_as(y)
        accumulator.update(pred, y, dataset.in_region_mask)
    return accumulator.compute()


def interpolation_predict(x: torch.Tensor, coarse_indices: list[int]) -> torch.Tensor:
    return torch.stack([x[..., index] for index in coarse_indices], dim=-1)


class InterpolationWrapper(nn.Module):
    def __init__(self, coarse_indices: list[int]) -> None:
        super().__init__()
        self.coarse_indices = coarse_indices

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return interpolation_predict(x, self.coarse_indices)


def train_mlp(config: dict, train_dataset: WeatherGraphDataset, val_dataset: WeatherGraphDataset | None, device: torch.device):
    model = build_mlp_baseline_from_config(config["baselines"]["mlp"])
    model.to(device)
    optimizer = AdamW(
        model.parameters(),
        lr=float(config["baselines"]["mlp"]["learning_rate"]),
        weight_decay=float(config["baselines"]["mlp"]["weight_decay"]),
    )
    from src.models.losses import masked_mse
    from src.utils.normalization import affine_parameters
    _, scales = affine_parameters(4, None, config["loss"].get("channel_scales"))
    scales = scales.to(device)
    from src.training.metrics import normalized_score
    import copy
    weights = torch.tensor(config["loss"]["channel_weights"], device=device)
    best_score = float("inf")
    loader = DataLoader(
        train_dataset,
        batch_size=int(config["baselines"]["mlp"]["batch_size"]),
        sampler=MonthlySampler(train_dataset),
        num_workers=0,
        collate_fn=collate_samples,
    )
    for _ in range(int(config["baselines"]["mlp"]["epochs"])):
        model.train()
        for batch in loader:
            optimizer.zero_grad(set_to_none=True)
            prediction = model(batch["x"].to(device))
            y = batch["y"].to(device)
            loss = masked_mse(prediction / scales, y / scales, weights)
            if not torch.isfinite(y).any():
                continue
            loss.backward()
            optimizer.step()
        current = normalized_score(evaluate_model(model, val_dataset, device), config)
        if current < best_score:
            best_score, best_state = current, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    train_metrics = evaluate_model(model, train_dataset, device)
    val_metrics = evaluate_model(model, val_dataset, device) if val_dataset is not None else {}
    return model, train_metrics, val_metrics


def _sample_row_indices(length: int, max_rows: int, rng: random.Random) -> list[int]:
    if length <= max_rows:
        return list(range(length))
    return rng.sample(range(length), max_rows)


def rows_from_dataset(dataset: WeatherGraphDataset, max_rows: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    if max_rows <= 0:
        raise ValueError("max_train_rows must be positive")
    rng = random.Random(seed)
    nodes = dataset.static_x.shape[0]
    indices = sorted(_sample_row_indices(len(dataset) * nodes, max_rows, rng))
    features = []
    targets = []
    from itertools import groupby
    for timestep, rows in groupby(indices, key=lambda index: index // nodes):
        sample = dataset[timestep]
        selected = [index % nodes for index in rows]
        x, y = sample["x"][selected], sample["y"][selected]
        valid = torch.isfinite(x).all(-1) & torch.isfinite(y).all(-1)
        features.append(x[valid])
        targets.append(y[valid])
    if not features or not sum(len(y) for y in targets):
        raise ValueError("No finite sampled training rows")
    return torch.cat(features, dim=0), torch.cat(targets, dim=0)


def train_xgboost(config: dict, train_dataset: WeatherGraphDataset, val_dataset: WeatherGraphDataset | None):
    try:
        from sklearn.multioutput import MultiOutputRegressor
        from xgboost import XGBRegressor
    except Exception as exc:
        raise SystemExit("xgboost baseline needs `pip install xgboost`.") from exc

    cfg = config["baselines"]["xgboost"]
    x_train, y_train = rows_from_dataset(train_dataset, int(cfg["max_train_rows"]), int(cfg["random_state"]))
    model = MultiOutputRegressor(
        XGBRegressor(
            n_estimators=int(cfg["n_estimators"]),
            max_depth=int(cfg["max_depth"]),
            learning_rate=float(cfg["learning_rate"]),
            subsample=float(cfg["subsample"]),
            colsample_bytree=float(cfg["colsample_bytree"]),
            reg_lambda=float(cfg["reg_lambda"]),
            random_state=int(cfg["random_state"]),
            tree_method="hist",
            device=cfg.get("device", "cpu"),
            objective="reg:squarederror",
        )
    )
    model.fit(x_train.numpy(), y_train.numpy())

    train_metrics = evaluate_xgboost_model(model, train_dataset)
    val_metrics = evaluate_xgboost_model(model, val_dataset) if val_dataset is not None else {}
    return model, train_metrics, val_metrics


def mean_rmse(metrics: dict[str, float]) -> float:
    keys = [key for key in metrics if key.endswith("_rmse")]
    return sum(metrics[key] for key in keys) / len(keys) if keys else float("nan")


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    dynamic_dir = resolve_path(args.dynamic_dir or config["era5"]["processed_output_dir"])
    target_dir = resolve_path(args.target_dir or config["targets"]["output_dir"])
    output_dir = resolve_path(args.output_dir or config["baselines"]["output_dir"]) / args.model
    output_dir.mkdir(parents=True, exist_ok=True)
    if any(output_dir.iterdir()):
        raise ValueError(f"Refusing to overwrite {output_dir}; choose a new output directory")
    torch.manual_seed(config["training"]["seed"])

    train_dataset, val_dataset, test_dataset, train_months, val_months, test_months = build_month_datasets(
        config, dynamic_dir, target_dir, args.train_months, args.val_months
    )

    if args.model == "interpolation":
        model = InterpolationWrapper(list(config["baselines"]["interpolation"]["coarse_feature_indices"]))
        train_metrics = evaluate_model(model, train_dataset, torch.device("cpu"))
        val_metrics = evaluate_model(model, val_dataset, torch.device("cpu")) if val_dataset is not None else {}
        test_metrics = evaluate_model(model, test_dataset, torch.device("cpu")) if test_dataset is not None else {}
        artifact = None
    elif args.model == "mlp":
        model, train_metrics, val_metrics = train_mlp(
            config,
            train_dataset,
            val_dataset,
            resolve_device(args.device or config["training"]["device"]),
        )
        test_metrics = (
            evaluate_model(model, test_dataset, resolve_device(args.device or config["training"]["device"]))
            if test_dataset is not None
            else {}
        )
        artifact = output_dir / "model.pt"
        torch.save(model.state_dict(), artifact)
    else:
        model, train_metrics, val_metrics = train_xgboost(config, train_dataset, val_dataset)
        test_metrics = evaluate_xgboost_model(model, test_dataset) if test_dataset is not None else {}
        artifact = output_dir / "model.pkl"
        with artifact.open("wb") as handle:
            pickle.dump(model, handle)

    metrics = {
        "model": args.model,
        "train_months": train_months,
        "val_months": val_months,
        "test_months": test_months,
        "train": train_metrics,
        "validation": val_metrics,
        "test": test_metrics,
        "primary_metric": config["baselines"]["primary_metric"],
        "validation_primary_value": normalized_score(val_metrics, config),
        "graph_id": train_dataset.graph_id,
        "train_data_id": train_dataset.data_id,
        "validation_data_id": val_dataset.data_id,
    }
    with (output_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
    print(metrics)
    if artifact is not None:
        print(f"saved {artifact}")
    (output_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))


if __name__ == "__main__":
    main()
