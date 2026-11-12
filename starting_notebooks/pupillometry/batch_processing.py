"""Process recordings in parallel and collect the requested diagnostics."""

from collections import defaultdict
from joblib import Parallel, delayed, parallel_config
import pandas as pd

from .config import PIPELINES
from .diagnostics import quality_summary
from .information import raw_processed_information
from .io import discover_recordings, load_pupil_recording
from .preprocessing import clean_pupil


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


def _recording_tables(path, config, signal_config):
    rec = load_pupil_recording(path)
    quality = []
    for pipeline in PIPELINES:
        cleaned = clean_pupil(rec.samples, pipeline, config)
        quality.extend(quality_summary(rec, cleaned, pipeline))
        del cleaned
    inventory = {"participant": rec.participant, "day": rec.day, "task": rec.task,
                 "samples": len(rec.samples), "duration_s": rec.info["end_s"],
                 "effective_rate_hz": rec.info["effective_rate_hz"],
                 "reconstructed_rate_hz": rec.info["reconstructed_rate_hz"],
                 "rate_discrepancy_percent": rec.info["rate_discrepancy_percent"],
                 "export_padding_removed_per_channel": rec.channels.export_padding_removed.max(),
                 "events": len(rec.events), "recording": path.stem}
    return {"recordings": pd.DataFrame([inventory]),
            "quality_by_recording_eye": pd.DataFrame(quality),
            "raw_processed_mutual_information": raw_processed_information(rec, config, signal_config)}


def _process_recording(path, data_dir, config, signal_config, continue_on_error):
    print(f"Processing {path.relative_to(data_dir)}", flush=True)
    if not continue_on_error:
        return _recording_tables(path, config, signal_config), None
    try:
        return _recording_tables(path, config, signal_config), None
    except Exception as exc:
        print(f"  Skipped: {type(exc).__name__}: {exc}", flush=True)
        return None, {"recording": str(path.relative_to(data_dir)),
                      "error_type": type(exc).__name__, "message": str(exc)}


def collect_recordings(paths, data_dir, config, signal_config, continue_on_error = True, n_jobs=8):
    tables, errors = defaultdict(list), []
    with parallel_config(backend="loky", inner_max_num_threads=1):
        results = Parallel(n_jobs=n_jobs, return_as="generator", batch_size=1)(
            delayed(_process_recording)(p, data_dir, config, signal_config, continue_on_error)
            for p in paths)
        for result, error in results:
            if error:
                errors.append(error)
            else:
                for name, frame in result.items():
                    tables[name].append(frame)
    return tables, errors
