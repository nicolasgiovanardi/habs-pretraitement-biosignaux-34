"""Run raw/processed MI, sample coverage, and signal roughness in batches."""

from pathlib import Path
from joblib import effective_n_jobs

from .batch_jobs.execution import collect_recordings, select_recordings
from .batch_jobs.reporting import assemble_tables, batch_metadata, write_results
from .config import ReconstructionConfig, PupilConfig, SignalInformationConfig, config_dict
from .batch_jobs.cli import main


def run_batch(data_dir, out_dir, *, layer="CURATED", participants=None,
              max_recordings=None, config=PupilConfig(), continue_on_error=False,
              signal_information_config=SignalInformationConfig(), n_jobs=8, reconstruction_config=ReconstructionConfig()):
    """Evaluate recordings without labels, feature extraction, or model training."""
    data_dir, out_dir = Path(data_dir).resolve(), Path(out_dir).resolve()
    paths = select_recordings(data_dir, layer, participants, max_recordings)
    if out_dir == data_dir or data_dir in out_dir.parents:
        raise ValueError("Choose an output directory outside the input dataset")
    workers = min(len(paths), effective_n_jobs(n_jobs))
    print(f"Found {len(paths)} {layer} recordings; using {workers} workers.", flush=True)
    collected, errors = collect_recordings(
        paths, data_dir, config, signal_information_config, continue_on_error, workers, reconstruction_config)
    tables = assemble_tables(collected, errors)
    metadata = batch_metadata(paths, data_dir, tables, config, signal_information_config, layer)
    metadata["workers"] = workers
    metadata["reconstruction_config"] = config_dict(reconstruction_config)
    metadata["metrics"].extend(["reconstruction_mae_mm", "reconstruction_rmse_mm"])
    metadata["reconstruction_reference"] = "artificial gaps in observed, unflagged samples; not real blinks"
    metadata = write_results(tables, out_dir, metadata)
    if metadata["processed_recordings"] == 0:
        raise RuntimeError(f"No recordings processed; see {out_dir / 'processing_errors.csv'}")
    return metadata


if __name__ == "__main__":
    raise SystemExit(main())
