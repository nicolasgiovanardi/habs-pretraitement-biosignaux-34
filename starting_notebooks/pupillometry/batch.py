"""Minimal nine-method pupil masking comparison on curated BDF recordings.

Exports recording inventory and per-eye quality diagnostics. Reconstruction,
trial-marker scoring and legacy gaze checks are outside this focused workflow.
"""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

from joblib import Parallel, delayed, effective_n_jobs
import pandas as pd

from .config import BATCH_PIPELINES, PupilConfig
from .data.discovery import discover_recordings
from .data.loader import load_pupil_recording
from .data.metadata import MissingOculometryError
from .evaluation.artefact_reduction import quality_summary
from .processing.pipeline import clean_pupil


def _evaluate(path, config):
    recording = load_pupil_recording(path)
    rows = []
    for name in BATCH_PIPELINES:
        cleaned = clean_pupil(recording.samples, name, config)
        rows.extend(quality_summary(recording, cleaned, name, config))
    info = recording.info
    inventory = {
        "participant": recording.participant, "day": recording.day,
        "task": recording.task, "recording": path.stem,
        "samples": len(recording.samples), "duration_s": info["end_s"],
        "effective_rate_hz": info["effective_rate_hz"],
        "reconstructed_rate_hz": info["reconstructed_rate_hz"],
        "rate_discrepancy_percent": info["rate_discrepancy_percent"],
        "timebase_grid_drift_s": info["timebase_grid_drift_s"],
        "timestamp_source": info["timestamp_source"],
    }
    return inventory, rows


def _safe_evaluate(path, config, continue_on_error):
    try:
        return _evaluate(path, config), None
    except MissingOculometryError as exc:
        if not continue_on_error:
            raise
        return None, dict(recording=path.stem, error_type=type(exc).__name__,
                          message=str(exc))


def run_batch(data_dir, out_dir, *, layer="CURATED", participants=None,
              max_recordings=None, config=None, continue_on_error=False, n_jobs=-1):
    data_dir = Path(data_dir).resolve()
    out_dir = Path(out_dir).resolve()
    if out_dir == data_dir or data_dir in out_dir.parents:
        raise ValueError("Output directory must be outside the input dataset")
    paths = discover_recordings(data_dir, layer)
    if participants:
        missing = set(participants) - {path.parent.name for path in paths}
        if missing:
            raise FileNotFoundError(f"No {layer} recordings for {sorted(missing)}")
        paths = [path for path in paths if path.parent.name in set(participants)]
    if max_recordings is not None:
        if max_recordings < 1:
            raise ValueError("max_recordings must be positive")
        paths = paths[:max_recordings]
    if not paths:
        raise FileNotFoundError(f"No matching {layer} recordings under {data_dir}")
    config = PupilConfig() if config is None else config
    workers = max(1, min(len(paths), effective_n_jobs(n_jobs)))
    results = Parallel(n_jobs=workers)(
        delayed(_safe_evaluate)(path, config, continue_on_error) for path in paths)
    inventories, quality, errors = [], [], []
    for pair, error in results:
        if error:
            errors.append(error)
        else:
            inventory, rows = pair
            inventories.append(inventory)
            quality.extend(rows)
    if not inventories:
        raise RuntimeError("No recordings with oculometry were processed")
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(inventories).to_csv(out_dir / "recordings.csv", index=False)
    pd.DataFrame(quality).to_csv(out_dir / "quality_by_recording_eye.csv", index=False)
    pd.DataFrame(errors, columns=["recording", "error_type", "message"]).to_csv(
        out_dir / "processing_errors.csv", index=False)
    metadata = {
        "layer": layer, "processed_recordings": len(inventories),
        "failed_recordings": len(errors), "methods": list(BATCH_PIPELINES),
        "config": asdict(config), "workers": workers,
        "timestamp_note": "uniform export estimate, not hardware sample times",
        "jump_coverage_note": "speed-defined proxy, not independent artifact labels",
    }
    (out_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2))
    return metadata


def main(argv=None):
    parser = argparse.ArgumentParser(description="Nine-method pupil masking comparison")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("out/pupillometry_batch"))
    parser.add_argument("--layer", choices=("CURATED", "PREPROCESSED"), default="CURATED")
    parser.add_argument("--participants", nargs="+")
    parser.add_argument("--max-recordings", type=int)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--continue-on-error", action="store_true")
    args = vars(parser.parse_args(argv))
    metadata = run_batch(**args)
    print(f"Processed {metadata['processed_recordings']} recordings; "
          f"{metadata['failed_recordings']} skipped.")
    return 1 if metadata["failed_recordings"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
