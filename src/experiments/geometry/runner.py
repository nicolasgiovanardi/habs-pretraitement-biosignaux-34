"""Eye geometry, blocked regression and aggregate exploratory data."""
import argparse
import json
import numpy as np
import pandas as pd
from pathlib import Path
from src.experiments.geometry.features import (
    descriptive_rows,
    geometry_association_rows, geometry_features,
)
from src.experiments.geometry.tables import (
    OUTPUTS, event_geometry_rows, gaze_binned_rows,
    metadata_events, method_geometry_rows,
)
from src.pupillometry.clear import clean_pupil
from src.pupillometry.config import BATCH_PIPELINES, PupilConfig
from src.pupillometry.loader import MissingOculometryError, discover_recordings, load_pupil_recording


def evaluate_recording(rec, config):
    features = geometry_features(rec.samples)
    cleaned = {method: clean_pupil(rec.samples, method, config)
               for method in BATCH_PIPELINES}
    baseline = cleaned["mask_only"]
    events = metadata_events(rec)
    outputs = {
        "geometry_correlations": descriptive_rows(rec, features, baseline),
        "blocked_geometry_association": geometry_association_rows(rec, features, baseline),
        "gaze_maps": gaze_binned_rows(rec, features, baseline),
        "events_geometry": event_geometry_rows(rec, features, baseline, events),
        "method_geometry": method_geometry_rows(rec, features, cleaned),
        "method_overview": [],
    }
    for method, frame in cleaned.items():
        for eye in ("left", "right"):
            name = f"pupildiameter_{eye}"
            original = rec.samples[name].to_numpy(dtype=float)
            current = frame[name].to_numpy(dtype=float)
            observed = np.isfinite(original)
            retained = observed & np.isfinite(current)
            n = int(observed.sum())
            kept = int(retained.sum())
            rejected = n - kept
            outputs["method_overview"].append(dict(
                participant=rec.participant, recording=rec.path.stem,
                task=rec.task, method=method, eye=eye,
                input_present_pct=100*observed.mean(),
                retained_observed_pct=100*kept/n if n else float("nan"),
                rejected_observed_pct=100*rejected/n if n else float("nan"),
                total_samples=len(original)))
    return outputs


def run(data_dir, out_dir, *, layer="CURATED", task="artefact",
        participants=None, max_recordings=4, continue_on_error=True,
        config=None):
    data_dir, out_dir = Path(data_dir).resolve(), Path(out_dir).resolve()
    if not data_dir.is_dir():
        raise FileNotFoundError(data_dir)
    if data_dir == out_dir or data_dir in out_dir.parents:
        raise ValueError("Output directory must not be inside the dataset directory")
    if task not in {"artefact", "resting-state", "emotion-video", "all"}:
        raise ValueError("Unsupported task")
    if max_recordings is not None and max_recordings < 1:
        raise ValueError("max_recordings must be positive or None")
    config = config if config is not None else PupilConfig()
    paths = discover_recordings(data_dir, layer)
    if task != "all":
        paths = [p for p in paths if f"_task-{task}_" in p.stem]
    if participants:
        chosen = set(participants)
        paths = [p for p in paths if p.parent.name in chosen]
    if max_recordings is not None:
        paths = paths[:max_recordings]
    if not paths:
        raise FileNotFoundError("No matching recordings found")
    results = {name: [] for name in OUTPUTS}
    processed = []
    out_dir.mkdir(parents=True, exist_ok=True)
    for path in paths:
        try:
            rec = load_pupil_recording(path)
            rowsets = evaluate_recording(rec, config)
            for name, rows in rowsets.items():
                results[name].extend(rows)
            processed.append({
                "recording": path.stem, "participant": rec.participant,
                "task": rec.task, "samples": len(rec.samples),
                "effective_rate_hz": rec.info["effective_rate_hz"],
                "reconstructed_rate_hz": rec.info["reconstructed_rate_hz"],
                "timebase_grid_drift_s": rec.info["timebase_grid_drift_s"],
                "timestamp_source": rec.info["timestamp_source"],
            })
            print(f"Geometry: {path.name} ({len(rec.samples)} eye samples)", flush=True)
        except MissingOculometryError as exc:
            results["errors"].append(dict(
                recording=path.stem, error_type=type(exc).__name__, message=str(exc)))
        except Exception as exc:
            if not continue_on_error:
                raise
            results["errors"].append(dict(
                recording=path.stem, error_type=type(exc).__name__, message=str(exc)))
    for name, columns in OUTPUTS.items():
        pd.DataFrame(results[name], columns=columns).to_csv(
            out_dir / f"{name}.csv", index=False)
    pd.DataFrame(processed).to_csv(out_dir / "recording_timebases.csv", index=False)
    manifest = dict(
        layer=layer, task=task, requested=len(paths), processed=len(processed),
        failed=len(results["errors"]),
        methods=list(BATCH_PIPELINES), config=vars(config),
        interpretation={
            "geometry": "association, not causal pupil-foreshortening correction",
            "optical_axis": "relative to within-recording median, not absolute gaze angle",
            "eyeball_centers": "relative per-eye changes; not interpupillary distance",
            "timestamps": "uniform estimates from BDF export, not hardware sample times",
            "blocked_cv": "quadratic-time baseline vs time plus geometry, 2-s purge",
            "sampling": "up to 12000 eligible rows for CV; full rows for descriptive metrics",
            "method_masks": "rejected originally finite observations; raw is unmasked",
            "review": "instructions and detector agreement are not artifact ground truth",
        })
    (out_dir / "report_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8")
    if not processed:
        raise RuntimeError("No geometry recordings analyzed; see errors.csv")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--layer", default="CURATED", choices=["CURATED", "PREPROCESSED"])
    parser.add_argument("--task", default="artefact",
                        choices=["artefact", "resting-state", "emotion-video", "all"])
    parser.add_argument("--participant", action="append", dest="participants")
    parser.add_argument("--max-recordings", type=int, default=4)
    parser.add_argument("--fail-fast", action="store_true")
    args = parser.parse_args()
    run(args.data_dir, args.out_dir, layer=args.layer, task=args.task,
        participants=args.participants, max_recordings=args.max_recordings,
        continue_on_error=not args.fail_fast)
