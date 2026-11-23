"""Assemble diagnostic tables and save reproducible run metadata."""

from dataclasses import asdict
from importlib.metadata import version
import json
import platform

import pandas as pd


TABLE_COLUMNS = {
    "recordings": [
        "participant", "day", "task", "samples", "duration_s",
        "effective_rate_hz", "reconstructed_rate_hz", "rate_discrepancy_percent",
        "timebase_grid_drift_s", "nominal_end_s", "timestamp_source",
        "export_padding_removed_per_channel", "events", "recording",
    ],
    "quality_by_recording_eye": [
        "recording", "participant", "task", "pipeline", "eye",
        "input_present_fraction", "flagged_fraction", "interpolated_fraction",
        "output_present_fraction", "median_abs_speed_mm_s",
        "input_missing_pct", "output_missing_pct", "rejected_observed_pct",
        "interpolated_pct", "p95_abs_speed_mm_s", "speed_outlier_threshold_mm_s",
        "speed_outlier_pct",
        "raw_jump_episodes", "covered_jump_episodes", "jump_episode_coverage_pct", "unchanged_retained_pct",
        "retained_observed_coverage_pct", "observed_retention_pct", "final_available_coverage_pct",
        "residual_discontinuities", "residual_discontinuity_rate_per_min", "evaluated_pair_duration_s",
        "retained_trials_pct", "evaluated_trials",
    ],
    "reconstruction_errors": [
        "recording", "participant", "task", "eye", "method", "gap_duration_s",
        "gaps", "seed", "median_bracket_duration_s", "hidden_samples", "scored_samples",
        "reconstructed_fraction", "mae_mm", "rmse_mm", "status",
    ],
    "quality_by_trial_eye": [
        "recording", "participant", "pipeline", "eye", "trial", "start_marker", "block",
        "start_s", "end_s", "marker_status", "end_marker", "samples", "retained_observed_coverage_pct", "observed_retention_pct",
        "final_available_coverage_pct", "input_missing_pct", "interpolated_pct",
        "rejected_observed_pct", "retained_trial", "status",
        "expected_end_s", "source_segment_end_s", "boundary_source",
    ],
}


def assemble_tables(collected, errors):
    tables = {
        name: (pd.concat(collected[name], ignore_index=True).reindex(columns=columns)
               if collected[name] else pd.DataFrame(columns=columns))
        for name, columns in TABLE_COLUMNS.items()
    }
    trials = tables["quality_by_trial_eye"]
    summary = trials.groupby(["recording", "pipeline", "eye"])["retained_trial"].agg(["mean", "count"])
    summary = summary.rename(columns={"mean": "retained_trials_pct", "count": "evaluated_trials"})
    summary["retained_trials_pct"] *= 100
    quality = tables["quality_by_recording_eye"].drop(columns=["retained_trials_pct", "evaluated_trials"])
    tables["quality_by_recording_eye"] = quality.merge(summary, on=["recording", "pipeline", "eye"], how="left")
    tables["processing_errors"] = pd.DataFrame(errors, columns=["recording", "error_type", "message"])
    return tables


def write_results(tables, out_dir, metadata):
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for name, table in tables.items():
        table.to_csv(out_dir / f"{name}.csv", index=False)
        written.append(f"{name}.csv")
    metadata.update(csv_files=written,
                    python=platform.python_version(),
                    packages={p: version(p) for p in (
                        "numpy", "pandas", "scipy", "scikit-learn", "pyedflib",
                        "pymovements", "joblib",
                    )})
    (out_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2))
    print(f"Saved {len(written)} CSVs to {out_dir}", flush=True)
    print(f"Completed {metadata['processed_recordings']} recordings; "
          f"{metadata['failed_recordings']} failures.", flush=True)
    return metadata


def batch_metadata(paths, data_dir, tables, config, layer):
    return {"layer": layer, "data_dir": str(data_dir), "config": asdict(config),
            "metrics": ["sample_coverage", "median_abs_speed_mm_s",
                        "jump_episode_coverage_pct", "observed_retention_pct", "unchanged_retained_pct",
                        "missing_pct", "rejected_observed_pct", "interpolated_pct",
                        "p95_abs_speed_mm_s", "speed_outlier_pct"],
            "additional_metrics": ["residual_discontinuity_rate_per_min", "retained_observed_coverage_pct",
                                   "final_available_coverage_pct", "retained_trial"],
            "jump_rate_protocol": "above raw median+multiplier*MAD; episodes per finite-pair minute",
            "trial_protocol": "paired markers.csv annotations; retained observed coverage; complete eye interval",
            "incomplete_marker_trials": len(tables["quality_by_trial_eye"].loc[
                lambda t: t.marker_status.ne("ok"), ["recording", "trial"]].drop_duplicates()),
            "export_truncated_trials": len(tables["quality_by_trial_eye"].loc[
                lambda t: t.marker_status.eq("truncated_by_export"), ["recording", "trial"]].drop_duplicates()),
            "reference_response_evaluation": "not run: requires trusted baseline-corrected reference responses",
            "decoding_evaluation": "not run: requires aligned held-out predictions",
            "binocular_innovation_protocol": (
                "unscaled within-recording differential-residual MAD; exploratory "
                "transductive scale, no finite-sample false-alarm guarantee"),
            "requested_recordings": [str(p.relative_to(data_dir)) for p in paths],
            "processed_recordings": len(tables["recordings"]),
            "failed_recordings": len(tables["processing_errors"])}
