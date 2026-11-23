"""Generate per-recording pupil geometry diagnostics on curated HABS recordings.

Run:
    python -m starting_notebooks.pupillometry.geometry_report sample out/geometry \
        --task artefact --max-recordings 1
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import BATCH_PIPELINES, PupilConfig
from .data.discovery import discover_recordings
from .data.loader import load_pupil_recording
from .data.metadata import MissingOculometryError
from .geometry import (geometry_features, descriptive_rows, gaze_binned_rows,
                       geometry_association_rows, metadata_events,
                       event_geometry_rows, method_geometry_rows)
from .geometry_plots import (plot_timeline, plot_gaze_maps, plot_axis_dependence,
                             plot_mask_comparison, plot_event_windows,
                             plot_method_geometry)
from .processing.pipeline import clean_pupil


OUTPUTS = {
    "geometry_correlations": ["participant", "recording", "task", "eye", "variable",
                              "spearman_rho", "paired_samples", "total_samples",
                              "retained_pct", "effective_rate_hz",
                              "reconstructed_rate_hz", "rate_discrepancy_pct"],
    "blocked_geometry_association": ["participant", "recording", "task", "eye",
                                     "paired_samples", "evaluated_samples",
                                     "baseline_rmse_mm", "geometry_rmse_mm",
                                     "mse_reduction_pct"],
    "gaze_maps": ["participant", "recording", "task", "eye", "bin_x", "bin_y",
                  "gaze_x_mid_px", "gaze_y_mid_px", "total_with_gaze",
                  "retained_with_gaze", "retained_fraction",
                  "median_pupil_mm", "median_shift_mm"],
    "events_geometry": ["participant", "recording", "task", "marker",
                        "trial_type", "instruction", "segment_onset_s",
                        "event_duration_s", "samples",
                        "median_gaze_x_px", "median_gaze_y_px",
                        "median_abs_interocular_difference_mm",
                        "left_rejected_pct", "left_median_retained_diameter_mm",
                        "left_median_axis_deflection_deg",
                        "right_rejected_pct", "right_median_retained_diameter_mm",
                        "right_median_axis_deflection_deg"],
    "method_geometry": ["participant", "recording", "task", "method", "eye",
                        "eccentricity_bin", "median_eccentricity_px",
                        "observed_samples", "rejected_observed",
                        "rejected_observed_pct"],
    "method_overview": ["participant", "recording", "task", "method", "eye",
                        "input_present_pct", "retained_observed_pct",
                        "rejected_observed_pct", "total_samples"],
    "errors": ["recording", "error_type", "message"],
}


def evaluate_recording(rec, folder, config, plot=True):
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
    if plot:
        folder.mkdir(parents=True, exist_ok=True)
        plot_timeline(rec, features, events, folder / "01_raw_geometry_timeline.png")
        gaze = pd.DataFrame(outputs["gaze_maps"])
        if not gaze.empty:
            plot_gaze_maps(gaze, folder / "02_gaze_pupil_maps.png")
        plot_axis_dependence(rec, features, baseline, folder / "03_geometry_dependence.png")
        plot_mask_comparison(rec, cleaned, events, folder / "04_mask_comparison.png")
        plot_event_windows(rec, features, events, folder / "05_instruction_windows.png")
        method_bins = pd.DataFrame(outputs["method_geometry"])
        if not method_bins.empty:
            plot_method_geometry(method_bins, folder / "06_mask_vs_gaze.png")
    return outputs


def run(data_dir, out_dir, *, layer="CURATED", task="artefact",
        participants=None, max_recordings=4, max_plots=4, continue_on_error=True,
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
    if max_plots < 0:
        raise ValueError("max_plots must be nonnegative")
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
    for i, path in enumerate(paths):
        try:
            rec = load_pupil_recording(path)
            # Figures contain raw signal traces; write to the requested local
            # output directory, not to a checked-in repository folder.
            plot_dir = out_dir / "figures" / path.stem
            rowsets = evaluate_recording(rec, plot_dir, config,
                                         plot=i < max_plots)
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
        failed=len(results["errors"]), plots_requested=max_plots,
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
    parser.add_argument("--max-plots", type=int, default=4)
    parser.add_argument("--fail-fast", action="store_true")
    args = parser.parse_args()
    run(args.data_dir, args.out_dir, layer=args.layer, task=args.task,
        participants=args.participants, max_recordings=args.max_recordings,
        max_plots=args.max_plots, continue_on_error=not args.fail_fast)


if __name__ == "__main__":
    main()
