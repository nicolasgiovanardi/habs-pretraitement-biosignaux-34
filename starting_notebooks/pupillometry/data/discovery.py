"""Discover curated or preprocessed BDF recordings."""
from pathlib import Path


def discover_recordings(data_dir, layer="CURATED"):
    if layer not in {"CURATED", "PREPROCESSED"}:
        raise ValueError("layer must be CURATED or PREPROCESSED")
    return sorted(Path(data_dir).glob(f"{layer}/P*/P*_task-*_multimodal.bdf"))
