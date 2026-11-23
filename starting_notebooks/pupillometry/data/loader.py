from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyedflib

from .metadata import read_eye_channel, recording_metadata


@dataclass
class PupilRecording:
    path: Path
    participant: str
    day: int
    task: str
    samples: pd.DataFrame
    channels: pd.DataFrame
    events: pd.DataFrame
    info: dict


def estimated_timestamps(onset, end_s, n, rate):
    """Uniform export-time estimate, not recovered hardware timestamps.

    Grid drift is the endpoint disagreement against the effective-rate grid,
    not a statistical bound on acquisition-time errors.
    """
    if not np.isfinite([onset, end_s, rate]).all() or rate <= 0 or n < 2 or end_s <= onset:
        raise ValueError("Invalid export timebase")
    timeline = np.linspace(onset, end_s, n)
    reconstructed = (n - 1) / (end_s - onset)
    drift = abs((end_s - onset) - (n - 1) / rate)
    return timeline, reconstructed, drift


def load_pupil_recording(path):
    """Read eye channels and annotations; timestamps follow the sidecar estimate."""
    path = Path(path)
    match, sidecar, indices, correction, provenance = recording_metadata(path)
    rate = float(correction["EffectiveSamplingFrequency"])
    onset = float(correction.get("OnsetSeconds", 0))
    columns, rows = {}, []
    with pyedflib.EdfReader(str(path)) as reader:
        master_rate = max(reader.getSampleFrequencies())
        total = sidecar.get("TotalSamples")
        if not isinstance(total, int) or total <= 1:
            raise ValueError("A positive TotalSamples is needed to exclude BDF record padding")
        end_s = (total - 1) / master_rate
        if onset >= end_s:
            raise ValueError("Eye-stream onset is beyond the recording end")
        filler_count = round(onset * rate)
        for idx, detail in zip(indices, correction["Channels"], strict=True):
            values, row = read_eye_channel(reader, idx, detail, provenance, filler_count, rate)
            columns[detail["name"]] = values
            rows.append(row)
        times, durations, descriptions = reader.readAnnotations()
    if len({len(v) for v in columns.values()}) != 1:
        raise ValueError("Unequal packed channel lengths; exact sample alignment is unknown")
    n = len(next(iter(columns.values())))
    if n < 2:
        raise ValueError("Not enough eye samples")
    samples = pd.DataFrame(columns)
    time_s, reconstructed_rate, grid_drift_s = estimated_timestamps(onset, end_s, n, rate)
    samples.insert(0, "time_s", time_s)
    events = pd.DataFrame({"time_s": times, "duration_s": durations, "description": descriptions})
    events["code"] = pd.to_numeric(events.description, errors="coerce")
    info = {"effective_rate_hz": rate, "reconstructed_rate_hz": reconstructed_rate,
            "rate_discrepancy_percent": 100 * (reconstructed_rate / rate - 1),
            "timebase_grid_drift_s": grid_drift_s,
            "nominal_end_s": onset + (n - 1) / rate,
            "onset_s": onset, "end_s": end_s,
            "timestamp_source": "uniform estimate from BDF export and record map; not hardware times",
            "source_nan_counts": {name: provenance[name].get("source_nan_count") for name in columns}}
    return PupilRecording(path, match[1], int(match[2]), match[3], samples, pd.DataFrame(rows), events, info)
