"""Identity and unit contracts for graph-aligned monthly tensors."""
import hashlib

import torch


INPUT_UNITS = ["K", "kg/kg", "m/s", "m/s", "m^2 s^-2", "m"]
TARGET_UNITS = ["K", "m", "m/s", "m/s"]
TARGET_NAMES = ["t2m_target", "precipitation_target", "u10m_target", "v10m_target"]


def graph_id(graph):
    pos, mask = graph["pos"], graph.get("in_region_mask")
    if mask is None or mask.dtype != torch.bool or mask.shape != pos.shape[:1] or not mask.any():
        raise ValueError("Graph needs an explicit nonempty strict-region mask; rebuild the graph")
    if pos.ndim != 2 or pos.shape[1] != 2 or not torch.isfinite(pos).all():
        raise ValueError("Invalid graph coordinates")
    digest = hashlib.sha256(pos.cpu().double().contiguous().numpy().tobytes())
    digest.update(mask.cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def validate_target(package, fingerprint):
    meta = package.get("metadata", {})
    rain = meta.get("precipitation", {})
    if (meta.get("graph_id") != fingerprint or not fingerprint or meta.get("units") != TARGET_UNITS
            or package.get("target_names") != TARGET_NAMES or rain.get("deaccumulated") is not True
            or rain.get("units") != "m" or rain.get("interval") != "1h" or rain.get("accumulation") != "hourly"
            or rain.get("time_convention") != "accumulation_ending_at_timestamp"):
        raise ValueError("Incompatible graph, target channels, or hourly precipitation metadata; rebuild targets")
