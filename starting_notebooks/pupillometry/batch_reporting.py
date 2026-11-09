"""Save the requested metrics and run metadata."""

from dataclasses import asdict
from importlib.metadata import version
import json
import platform

import pandas as pd


def assemble_tables(collected, errors):
    names = ("recordings", "quality_by_recording_eye", "raw_processed_mutual_information")
    tables = {name: pd.concat(collected[name], ignore_index=True) for name in names}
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
                    packages={p: version(p) for p in ("numpy", "pandas", "scipy", "scikit-learn", "pyedflib")})
    (out_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2))
    print(f"Saved {len(written)} CSVs to {out_dir}", flush=True)
    print(f"Completed {metadata['processed_recordings']} recordings; "
          f"{metadata.get('failed_recordings', 0)} failures.", flush=True)
    return metadata


def batch_metadata(paths, data_dir, tables, config, signal_config, layer):
    return {"layer": layer, "data_dir": str(data_dir), "config": asdict(config),
            "signal_information_config": asdict(signal_config),
            "metrics": ["raw_processed_mi_bits", "sample_coverage", "median_abs_speed_mm_s"],
            "requested_recordings": [str(p.relative_to(data_dir)) for p in paths],
            "processed_recordings": len(tables["recordings"]),
            "failed_recordings": len(tables.get("processing_errors", []))}
