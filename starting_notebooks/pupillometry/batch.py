"""Run all ten masking methods and summarize fixed-threshold results."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config

from .config import BATCH_PIPELINES, PupilConfig
from .analysis import summarize
from .data.loader import discover_recordings, load_pupil_recording, MissingOculometryError
from .evaluation.artefact_reduction import quality_summary
from .evaluation.pillars import (synthetic_gap_rows, synthetic_pulse_rows,
                                 summarize_preservation)
from .processing.pipeline import clean_pupil
from .validation.binocular_probe import probe_recording


def batch_recording(path, config, continue_on_error):
    inventories, quality, probes, skipped, gaps, pulses = [], [], [], [], [], []
    try:
        recording = load_pupil_recording(path)
    except MissingOculometryError as exc:
        if not continue_on_error:
            raise
        skipped.append({"recording": path.stem, "reason": str(exc)})
        return [], [], [], skipped, [], []
    retained = {}
    for method in BATCH_PIPELINES:
        cleaned = clean_pupil(recording.samples, method, config)
        quality.extend(quality_summary(recording, cleaned, method, config))
        retained[method] = {
            eye: (np.isfinite(recording.samples[f"pupildiameter_{eye}"].to_numpy())
                  & np.isfinite(cleaned[f"pupildiameter_{eye}"].to_numpy()))
            for eye in ("left", "right")
        }
    gaps.extend(synthetic_gap_rows(recording, retained))
    pulses.extend(synthetic_pulse_rows(recording, retained, config))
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
    return inventories, quality, probes, skipped, gaps, pulses


def run_batch(data_dir, out_dir, *, participants=None, max_recordings=None,
              continue_on_error=False, config=None, n_jobs=1):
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
    with parallel_config(backend="loky", inner_max_num_threads=1):
        results = Parallel(n_jobs=n_jobs)(
            delayed(batch_recording)(path, config, continue_on_error) for path in paths)
    inventories, quality, probes, skipped, gaps, pulses = (
        [row for block in group for row in block] for group in zip(*results))
    if not inventories:
        raise RuntimeError("No recordings with oculometry were processed")
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(inventories).to_csv(out_dir / "recordings.csv", index=False)
    pd.DataFrame(quality).to_csv(out_dir / "quality.csv", index=False)
    pd.DataFrame(gaps).to_csv(out_dir / "synthetic_gaps.csv", index=False)
    pd.DataFrame(pulses).to_csv(out_dir / "synthetic_pulses.csv", index=False)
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
        "availability": "2-second complete windows with at least 80% finite samples",
        "gap_test": "100/200 ms held-out common-acceptance spans; common linear interpolation",
        "pulse_test": "shared binocular 0.25-mm smooth 2-second pulses; incremental rejection",
        "video_alignment": "unverified: no video timestamps or emotion labels used",
    }
    (out_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2))
    summarize(out_dir / "quality.csv", out_dir / "synthetic_probes.csv", out_dir)
    summarize_preservation(out_dir)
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
