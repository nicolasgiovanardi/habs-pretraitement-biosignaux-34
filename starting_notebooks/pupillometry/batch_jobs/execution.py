"""Process recordings in parallel and collect the requested diagnostics."""

from joblib import Parallel, delayed, parallel_config
import pandas as pd

from ..config import ReconstructionConfig, BATCH_PIPELINES
from ..evaluation.reconstruction import evaluate_reconstruction
from ..evaluation.artefact_reduction import quality_summary
from ..evaluation.data_availability import trial_quality
from ..data.discovery import discover_recordings, recording_trials
from ..data.loader import load_pupil_recording
from ..data.metadata import MissingOculometryError
from ..processing.pipeline import clean_pupil
from .reporting import TABLE_COLUMNS


def select_recordings(data_dir, layer, participants, max_recordings):
    paths = discover_recordings(data_dir, layer)
    if participants:
        missing = set(participants) - {p.parent.name for p in paths}
        if missing:
            raise FileNotFoundError(f"No {layer} recordings for participants: {sorted(missing)}")
        paths = [p for p in paths if p.parent.name in set(participants)]
    if max_recordings is not None:
        if max_recordings < 1:
            raise ValueError("max_recordings must be positive")
        paths = paths[:max_recordings]
    if not paths:
        raise FileNotFoundError(f"No multimodal BDF recordings under {data_dir / layer}")
    return paths


def recording_tables(path, config, reconstruction_config=ReconstructionConfig()):
    rec = load_pupil_recording(path)
    quality, trial_rows = [], []
    trials = recording_trials(rec.events, path)
    for pipeline in BATCH_PIPELINES:
        cleaned = clean_pupil(rec.samples, pipeline, config)
        quality.extend(quality_summary(rec, cleaned, pipeline, config))
        trial_rows.append(trial_quality(rec, cleaned, pipeline, trials, config))
    inventory = {"participant": rec.participant, "day": rec.day, "task": rec.task,
                 "samples": len(rec.samples), "duration_s": rec.info["end_s"],
                 "effective_rate_hz": rec.info["effective_rate_hz"],
                 "reconstructed_rate_hz": rec.info["reconstructed_rate_hz"],
                 "rate_discrepancy_percent": rec.info["rate_discrepancy_percent"],
                 "timebase_grid_drift_s": rec.info["timebase_grid_drift_s"],
                 "nominal_end_s": rec.info["nominal_end_s"],
                 "timestamp_source": rec.info["timestamp_source"],
                 "export_padding_removed_per_channel": rec.channels.export_padding_removed.max(),
                 "events": len(rec.events), "recording": path.stem}
    tables = {"recordings": pd.DataFrame([inventory]),
            "quality_by_recording_eye": pd.DataFrame(quality)}
    tables["reconstruction_errors"] = evaluate_reconstruction(rec, config, reconstruction_config)
    tables["quality_by_trial_eye"] = pd.concat(trial_rows, ignore_index=True)
    return tables


def process_recording(path, data_dir, config, continue_on_error, reconstruction_config):
    print(f"Processing {path.relative_to(data_dir)}", flush=True)
    try:
        return recording_tables(path, config, reconstruction_config), None
    except MissingOculometryError as exc:
        if not continue_on_error:
            raise
        print(f"  Skipped: {type(exc).__name__}: {exc}", flush=True)
        return None, {"recording": str(path.relative_to(data_dir)),
                      "error_type": type(exc).__name__, "message": str(exc)}
    except Exception as exc:
        exc.add_note(f"Recording: {path}")
        raise


def collect_recordings(paths, data_dir, config, continue_on_error=True,
                       n_jobs=-1, reconstruction_config=ReconstructionConfig()):
    tables, errors = {name: [] for name in TABLE_COLUMNS}, []
    with parallel_config(backend="loky", inner_max_num_threads=1):
        results = Parallel(n_jobs=n_jobs, return_as="generator", batch_size=1)(
            delayed(process_recording)(p, data_dir, config, continue_on_error, reconstruction_config)
            for p in paths)
        for result, error in results:
            if error:
                errors.append(error)
            else:
                if result.keys() != tables.keys():
                    raise ValueError("Recording result tables do not match the required output tables")
                for name, frame in result.items():
                    tables[name].append(frame)
    return tables, errors
