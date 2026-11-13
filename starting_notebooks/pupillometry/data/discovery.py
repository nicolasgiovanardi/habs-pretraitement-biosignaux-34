"""Find recordings in exactly one dataset layer."""

from pathlib import Path


def discover_recordings(data_dir, layer="CURATED"):
    """Discover every local task in one layer, never duplicate both layers."""
    if layer not in {"CURATED", "PREPROCESSED"}:
        raise ValueError("layer must be CURATED or PREPROCESSED")
    return sorted(Path(data_dir).glob(f"{layer}/P*/P*_task-*_multimodal.bdf"))
