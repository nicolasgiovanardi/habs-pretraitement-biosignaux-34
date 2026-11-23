"""One experiment: nine masking methods, common metrics, simple descriptive analysis."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import BATCH_PIPELINES, PupilConfig
from .analysis import summarize
from .geometry import (geometry_rows, summarize_geometry, FEATURE_COLUMNS, REJECTION_COLUMNS, MAP_COLUMNS)
from .data.loader import discover_recordings, load_pupil_recording, MissingOculometryError
from .evaluation.artefact_reduction import quality_summary
from .processing.pipeline import clean_pupil
from .validation.binocular_probe import probe_recording


def run_batch(data_dir, out_dir, *, participants=None, max_recordings=None,
              continue_on_error=False, config=None):
    data_dir, out_dir = Path(data_dir).resolve(), Path(out_dir).resolve()
    if data_dir == out_dir or data_dir in out_dir.parents:
        raise ValueError("Output directory must be outside the dataset")
    paths = discover_recordings(data_dir, "CURATED")
    if participants is not None:
        paths = [p for p in paths if p.parent.name in set(participants)]
    if max_recordings is not None:
        if max_recordings < 1:
            raise ValueError("max_recordings must be positive")
        paths = paths[:max_recordings]
    if not paths:
        raise FileNotFoundError("No CURATED recordings found")
    config = PupilConfig() if config is None else config
    inventories, quality, probes, skipped = [], [], [], []
    geometry_features_rows, geometry_rejection_rows, gaze_map_rows = [], [], []
    for path in paths:
        try:
            recording = load_pupil_recording(path)
        except MissingOculometryError as exc:
            if not continue_on_error:
                raise
            skipped.append({"recording": path.stem, "reason": str(exc)})
            continue
        retained = {}
        for method in BATCH_PIPELINES:
            cleaned = clean_pupil(recording.samples, method, config)
            quality.extend(quality_summary(recording, cleaned, method, config))
            retained[method] = {
                eye: (np.isfinite(recording.samples[f"pupildiameter_{eye}"].to_numpy())
                      & np.isfinite(cleaned[f"pupildiameter_{eye}"].to_numpy()))
                for eye in ("left", "right")
            }
        feature_rows, rejection_rows, map_rows = geometry_rows(recording, retained)
        geometry_features_rows.extend(feature_rows)
        geometry_rejection_rows.extend(rejection_rows)
        gaze_map_rows.extend(map_rows)
        probes.extend(probe_recording(recording, config))
        inventories.append({
            "recording": path.stem,
            "participant": recording.participant,
            "task": recording.task,
            "samples": len(recording.samples),
            "effective_rate_hz": recording.info["effective_rate_hz"],
            "reconstructed_rate_hz": recording.info["reconstructed_rate_hz"],
            "rate_discrepancy_percent": recording.info["rate_discrepancy_percent"],
            "timebase_grid_drift_s": recording.info["timebase_grid_drift_s"],
        })
    if not inventories:
        raise RuntimeError("No recordings with oculometry were processed")
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(inventories).to_csv(out_dir / "recordings.csv", index=False)
    pd.DataFrame(quality).to_csv(out_dir / "quality.csv", index=False)
    pd.DataFrame(geometry_features_rows, columns=FEATURE_COLUMNS).to_csv(
        out_dir / "geometry_features.csv", index=False)
    pd.DataFrame(geometry_rejection_rows, columns=REJECTION_COLUMNS).to_csv(
        out_dir / "geometry_rejection.csv", index=False)
    pd.DataFrame(gaze_map_rows, columns=MAP_COLUMNS).to_csv(
        out_dir / "geometry_gaze_map.csv", index=False)
    pd.DataFrame(probes, columns=[
        "participant", "recording", "scenario", "method", "injection_sites",
        "newly_left_rejected", "newly_right_rejected",
        "newly_both_rejected", "newly_either_rejected",
    ]).to_csv(out_dir / "synthetic_probes.csv", index=False)
    pd.DataFrame(skipped, columns=["recording", "reason"]).to_csv(
        out_dir / "skipped.csv", index=False)
    metadata = {
        "methods": list(BATCH_PIPELINES),
        "thresholds": asdict(config),
        "processed": len(inventories),
        "skipped": len(skipped),
        "timebase": "uniform export estimate; not hardware sample times",
        "jump_proxy": "raw speed episodes; not artifact labels",
        "probes": "synthetic interventions; not real artifact ground truth",
        "geometry": "recording-relative optical axes and eye centers; gaze in pixels",
    }
    (out_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2))
    summarize(out_dir / "quality.csv", out_dir / "synthetic_probes.csv", out_dir)
    summarize_geometry(out_dir)
    return metadata


def main():
    parser = argparse.ArgumentParser(description="Focused pupil artifact study")
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--participant", action="append", dest="participants")
    parser.add_argument("--max-recordings", type=int)
    parser.add_argument("--continue-on-error", action="store_true")
    args = parser.parse_args()
    result = run_batch(**vars(args))
    print(f"Processed {result['processed']} recordings; skipped {result['skipped']}.")


if __name__ == "__main__":
    main()
