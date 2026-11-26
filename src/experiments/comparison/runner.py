"""Nine-method study: quality, preservation and participant comparisons."""
import argparse
import json
import numpy as np
import pandas as pd
from dataclasses import asdict
from joblib import Parallel, delayed, parallel_config
from pathlib import Path
from src.evaluation.metrics import artifact_probes, quality_summary
from src.evaluation.metrics.preservation import synthetic_gap_rows, synthetic_pulse_rows
from src.evaluation.metrics.preservation_summary import summarize_preservation
from src.experiments.comparison.summary import (
    paired_report, summarize, summarize_probes,
)
from src.experiments.validation import PILOT
from src.pupillometry.clear import clean_pupil
from src.pupillometry.config import BATCH_PIPELINES, PupilConfig
from src.pupillometry.loader import MissingOculometryError, discover_recordings, load_pupil_recording


def batch_recording(path, config, continue_on_error, include_probes=False):
    quality = []
    try:
        recording = load_pupil_recording(path)
    except MissingOculometryError as exc:
        if not continue_on_error:
            raise
        return [], [], [{"recording": path.stem, "reason": str(exc)}], [], [], []
    retained = {}
    for method in BATCH_PIPELINES:
        cleaned = clean_pupil(recording.samples, method, config)
        quality.extend(quality_summary(recording, cleaned, method, config))
        retained[method] = {
            eye: (np.isfinite(recording.samples[f"pupildiameter_{eye}"].to_numpy())
                  & np.isfinite(cleaned[f"pupildiameter_{eye}"].to_numpy()))
            for eye in ("left", "right")
        }
    inventory = {
        "recording": path.stem,
        "participant": recording.participant,
        "task": recording.task,
        "samples": len(recording.samples),
        "effective_rate_hz": recording.info["effective_rate_hz"],
        "reconstructed_rate_hz": recording.info["reconstructed_rate_hz"],
        "rate_discrepancy_percent": recording.info["rate_discrepancy_percent"],
        "timebase_grid_drift_s": recording.info["timebase_grid_drift_s"],
    }
    return ([inventory], quality, [], synthetic_gap_rows(recording, retained),
            synthetic_pulse_rows(recording, retained, config),
            artifact_probes(recording, retained, config) if include_probes else [])


def run_batch(data_dir, out_dir, *, participants=None, max_recordings=None,
              continue_on_error=False, config=None, n_jobs=1, include_probes=False):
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
            delayed(batch_recording)(path, config, continue_on_error, include_probes) for path in paths)
    inventories, quality, skipped, gaps, pulses, probes = (
        [row for block in group for row in block] for group in zip(*results))
    if not inventories:
        raise RuntimeError("No recordings with oculometry were processed")
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(inventories).to_csv(out_dir / "recordings.csv", index=False)
    pd.DataFrame(quality).to_csv(out_dir / "quality.csv", index=False)
    pd.DataFrame(gaps).to_csv(out_dir / "synthetic_gaps.csv", index=False)
    pd.DataFrame(pulses).to_csv(out_dir / "synthetic_pulses.csv", index=False)
    pd.DataFrame(skipped, columns=["recording", "reason"]).to_csv(
        out_dir / "skipped.csv", index=False)
    metadata = {
        "methods": list(BATCH_PIPELINES),
        "thresholds": asdict(config),
        "processed": len(inventories),
        "skipped": len(skipped),
        "timebase": "uniform export estimate; not hardware sample times",
        "jump_proxy": "raw speed episodes; not artifact labels",
        "availability": "2-second complete windows with at least 80% finite samples",
        "gap_test": "100/200 ms held-out common-acceptance spans; common linear interpolation",
        "pulse_test": "shared binocular 0.25-mm smooth 2-second pulses; incremental rejection",
        "video_alignment": "unverified: no video timestamps or emotion labels used",
    }
    (out_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2))
    summarize(out_dir / "quality.csv", out_dir)
    summarize_preservation(out_dir)
    if include_probes:
        paired_report(out_dir)
        summarize_probes(pd.DataFrame(probes), out_dir)
    return metadata


def run_study(data_dir, out_dir, *, participants=None, n_jobs=3, held_out=False):
    if held_out:
        cohort = {p.parent.name for p in discover_recordings(Path(data_dir), "CURATED")} - PILOT
        participants = sorted(cohort if participants is None else cohort.intersection(participants))
    run_batch(data_dir, out_dir, participants=participants, continue_on_error=True,
              n_jobs=n_jobs, include_probes=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--participant", action="append", dest="participants")
    parser.add_argument("--held-out", action="store_true", help="Exclude all four calibration participant IDs")
    parser.add_argument("--n-jobs", type=int, default=3)
    parser.add_argument("--batch-only", action="store_true",
                        help="Run only the nine-method quality and preservation study")
    parser.add_argument("--max-recordings", type=int)
    parser.add_argument("--continue-on-error", action="store_true")
    args = vars(parser.parse_args())
    if args.pop("batch_only"):
        args.pop("held_out")
        run_batch(**args)
    else:
        if args.pop("max_recordings") is not None:
            parser.error("--max-recordings requires --batch-only")
        args.pop("continue_on_error")
        run_study(**args)
