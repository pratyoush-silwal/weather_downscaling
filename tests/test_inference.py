import json
import pickle
import tempfile
import unittest
from pathlib import Path

import pandas as pd
import torch
import yaml

from src.data.contracts import graph_id, INPUT_UNITS, TARGET_UNITS
from src.data.dataset import FULL_FEATURE_NAMES, WeatherGraphDataset
from src.inference.predict import main
from src.models import build_mlp_baseline_from_config, build_pignn_from_config
from src.training.train import load_config


class InferenceTest(unittest.TestCase):
    def test_target_free_month_all_artifacts(self):
        from sklearn.multioutput import MultiOutputRegressor
        from xgboost import XGBRegressor

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = load_config("configs/default.yaml")
            cfg["model"].update(hidden_channels=8, edge_hidden_channels=4, message_hidden_channels=8, num_layers=1)
            (root / "config.yaml").write_text(yaml.safe_dump(cfg))
            graph = dict(pos=torch.tensor([[27., 84.], [27.1, 84.]]), static_x=torch.ones(2, 3),
                         edge_index=torch.tensor([[0, 1], [1, 0]]), edge_attr=torch.ones(2, 3),
                         in_region_mask=torch.tensor([True, False]))
            gid = graph_id(graph)
            torch.save(graph, root / "graph.pt")
            times = pd.date_range("2001-02-01", periods=672, freq="h").astype(str).tolist()
            dynamic = root / "era5_dynamic_200102.pt"
            torch.save(dict(x_dynamic=torch.rand(672, 2, 6), timestamps=times, time_features=torch.zeros(672, 2),
                            metadata=dict(graph_id=gid, units=INPUT_UNITS), dynamic_feature_names=FULL_FEATURE_NAMES[:6],
                            temporal_feature_names=FULL_FEATURE_NAMES[-2:]), dynamic)
            ds = WeatherGraphDataset(root / "graph.pt", dynamic)
            x = torch.stack([ds[i]["x"] for i in (0, -1)])
            gnn = build_pignn_from_config(cfg["model"]).eval()
            mlp = build_mlp_baseline_from_config(cfg["baselines"]["mlp"]).eval()
            torch.save(dict(model_state=gnn.state_dict(), config=cfg, graph_id=gid), root / "best.pt")
            torch.save(mlp.state_dict(), root / "model.pt")
            (root / "metrics.json").write_text(json.dumps(dict(graph_id=gid)))
            rows = x.reshape(-1, 11).numpy()
            tree = MultiOutputRegressor(XGBRegressor(n_estimators=2, n_jobs=1)).fit(rows, rows[:, :4])
            (root / "model.pkl").write_bytes(pickle.dumps(tree))
            with torch.no_grad():
                g = gnn(x, ds.edge_index, ds.edge_attr)
                cases = [("pignn", "best.pt", g), ("vanilla_gnn", "best.pt", g),
                         ("interpolation", None, x[..., [0, 5, 2, 3]]), ("mlp", "model.pt", mlp(x)),
                         ("xgboost", "model.pkl", torch.from_numpy(tree.predict(rows)).reshape(2, 2, 4))]
            for kind, artifact, expected in cases:
                with self.subTest(kind=kind):
                    args = ["--model", kind, "--config", str(root / "config.yaml"), "--graph", str(root / "graph.pt"),
                            "--dynamic-dir", tmp, "--output-dir", tmp, "--months", "200102", "--batch-size", "100",
                            "--device", "cpu"]
                    if artifact:
                        args += ["--artifact", str(root / artifact)]
                    main(args)
                    out = torch.load(root / f"{kind}_200102.pt", weights_only=True)
                    self.assertEqual(out["prediction"].shape, (672, 2, 4))
                    self.assertEqual(out["timestamps"], times)
                    self.assertEqual(out["units"], TARGET_UNITS)
                    torch.testing.assert_close(out["prediction"][[0, -1]], expected)
                    with self.assertRaises(FileExistsError):
                        main(args)
