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
        "export_padding_removed_per_channel", "events", "recording",
    ],
    "quality_by_recording_eye": [
        "recording", "participant", "task", "pipeline", "eye",
        "input_present_fraction", "flagged_fraction", "interpolated_fraction",
        "output_present_fraction", "median_abs_speed_mm_s",
        "input_missing_pct", "output_missing_pct", "rejected_observed_pct",
        "interpolated_pct", "p95_abs_speed_mm_s", "speed_outlier_threshold_mm_s",
        "speed_outlier_pct",
        "unfiltered_finite_samples", "filtering_status",
    ],
    "raw_processed_mutual_information": [
        "participant", "recording", "task", "eye", "pipeline", "bin_width_mm",
        "candidate_samples", "available_common_pairs", "n_pairs",
        "common_pair_fraction", "sample_spacing_s", "pipeline_finite_fraction",
        "mi_bits", "status", "surrogate_mean_bits", "surrogate_q025_bits",
        "surrogate_q975_bits", "n_surrogates", "constant_raw",
    ],
    "reconstruction_errors": [
        "recording", "participant", "task", "eye", "pipeline", "gap_duration_s",
        "gaps", "seed", "median_bracket_duration_s", "hidden_samples", "scored_samples",
        "reconstructed_fraction", "mae_mm", "rmse_mm", "status",
    ],
}


def assemble_tables(collected, errors):
    tables = {
        name: (pd.concat(collected[name], ignore_index=True)
               if collected[name] else pd.DataFrame(columns=columns))
        for name, columns in TABLE_COLUMNS.items()
    }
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


def batch_metadata(paths, data_dir, tables, config, signal_config, layer):
    return {"layer": layer, "data_dir": str(data_dir), "config": asdict(config),
            "signal_information_config": asdict(signal_config),
            "metrics": ["raw_processed_mi_bits", "sample_coverage", "median_abs_speed_mm_s",
                        "missing_pct", "rejected_observed_pct", "interpolated_pct",
                        "p95_abs_speed_mm_s", "speed_outlier_pct"],
            "requested_recordings": [str(p.relative_to(data_dir)) for p in paths],
            "processed_recordings": len(tables["recordings"]),
            "failed_recordings": len(tables["processing_errors"])}
