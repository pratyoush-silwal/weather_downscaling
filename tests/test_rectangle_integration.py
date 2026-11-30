"""Opt-in CPU smoke: RUN_REAL_WEATHER_SMOKE=1 python -B -m unittest discover -s tests."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import pandas as pd
import torch
import yaml


class EventThresholdTest(unittest.TestCase):
    def test_threshold_in_metres(self):
        from notebooks.cloud.compare_weather_models_cloud import precip_event_metrics
        truth = torch.tensor([0., .0001, .0003, .00002])
        pred = torch.tensor([.0002, .0001, 0., 0.])
        events = precip_event_metrics(truth, pred, threshold=.0001)
        self.assertEqual(events["observed_events"], 2)
        self.assertEqual(events["pod"], .5)
        self.assertEqual(events["far"], .5)
        self.assertAlmostEqual(events["csi"], 1/3)


@unittest.skipUnless(os.getenv("RUN_REAL_WEATHER_SMOKE") == "1", "requires local July/August 1990 archives")
class RectangleIntegration(unittest.TestCase):
    def test_real_hourly_experiment(self):
        cfg = yaml.safe_load(Path("configs/default.yaml").read_text())
        graph = torch.load(cfg["paths"]["graph_output"], weights_only=False)
        pos = graph["pos"]
        ids = ((pos[:, 0] >= 28) & (pos[:, 0] <= 28.1) & (pos[:, 1] >= 85.5) & (pos[:, 1] <= 85.6)).nonzero().flatten()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env = dict(os.environ, MPLCONFIGDIR=str(root / "mpl"), MPLBACKEND="Agg", OMP_NUM_THREADS="1")
            def run(script, *args):
                subprocess.run([sys.executable, "-B", script, "--config", str(root / "config.yaml"), *args],
                               env=env, check=True, stdout=subprocess.PIPE, text=True)
            edge = graph["edge_index"]
            keep = torch.isin(edge, ids).all(0)
            sub = {k: graph[k][ids] for k in ("pos", "static_x", "in_region_mask")}
            sub.update(edge_index=torch.searchsorted(ids, edge[:, keep].contiguous()), edge_attr=graph["edge_attr"][keep])
            torch.save(sub, root / "graph.pt")
            cfg["paths"]["graph_output"] = str(root / "graph.pt")
            for section, key, folder in [("era5", "processed_output_dir", "inputs"), ("era5land", "processed_output_dir", "land"),
                                         ("targets", "output_dir", "targets"), ("baselines", "output_dir", "baselines"),
                                         ("training", "checkpoint_dir", "run")]:
                cfg[section][key] = str(root / folder)
            raw = root / "raw"
            raw.mkdir()
            for month in ("199007", "199008"):
                for path in Path(cfg["era5"]["output_dir"]).glob("*" + month + ".nc"):
                    (raw / path.name).symlink_to(path.resolve())
            cfg["era5"]["output_dir"] = str(raw)
            cfg["model"].update(hidden_channels=8, edge_hidden_channels=4, message_hidden_channels=8, num_layers=1)
            cfg["training"].update(device="cpu", epochs=1, batch_size=32)
            cfg["baselines"]["mlp"].update(epochs=1, hidden_channels=8, batch_size=32)
            (root / "config.yaml").write_text(yaml.safe_dump(cfg))
            for script in ("preprocess_era5", "preprocess_era5land"):
                run(f"src/data/{script}.py", "--months", "199007", "199008")
            run("src/data/build_targets.py")
            split = ("--train-months", "199007", "--val-months", "199008")
            run("src/training/train.py", *split)
            run("src/training/train_baseline.py", "--model", "interpolation", *split)
            run("src/training/train_baseline.py", "--model", "mlp", *split)
            run("src/training/evaluate.py")
            report = root / "report"
            run("notebooks/cloud/compare_weather_models_cloud.py", "--output-dir", str(report), "--report", str(report / "report.md"))
            targets = torch.load(root / "targets/targets_199008.pt", weights_only=False)
            count = int((targets["y"][..., 1] >= .0001).sum())
            self.assertGreater(count, 0)
            self.assertTrue(torch.isfinite(targets["y"][0, :, 1]).all())
            for model in ("gnn", "interpolation", "mlp"):
                table = pd.read_csv(report / f"{model}_metrics.csv", index_col=0)
                self.assertEqual(table.loc["precipitation", "observed_events"], count)
            self.assertEqual(json.loads((root / "run/split.json").read_text())["validation"], ["199008"])
