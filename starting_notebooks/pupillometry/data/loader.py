from dataclasses import dataclass
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
import pyedflib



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


def read_record_map(path):
    return json.loads(Path(path).with_suffix(".record_map").read_text(encoding="utf-8"))


def record_groups(record_map):
    return [(name, spec) for stream in record_map["stream_map"].values()
            for name, spec in stream.items()]


def channel_indices(spec):
    if "channel_ranges" in spec:
        first, last = spec["channel_ranges"]
        return list(range(int(first), int(last) + 1))
    return list(spec["channel_indices"])


def channel_label_matches(name, label):
    return name == label or (len(label) == 16 and name.startswith(label))


class MissingOculometryError(ValueError):
    """Recording has no eye stream; eligible for an explicit batch skip."""


def recording_metadata(path):
    match = re.fullmatch(r"(P\d+)_day-(\d+)_task-(.+)_multimodal", path.stem)
    if match is None:
        raise ValueError(f"Unexpected recording filename: {path.name}")
    sidecar = read_record_map(path)
    specs = [spec for name, spec in record_groups(sidecar)
             if name.lower() not in {"bdf annotations", "edf annotations"}
             and spec["correction"]["RecordType"].lower() == "oculometry"]
    if not specs:
        raise MissingOculometryError(f"No oculometry stream: {path}")
    if len(specs) != 1:
        raise ValueError(f"Expected one oculometry stream: {path}")
    spec = specs[0]
    indices = channel_indices(spec)
    correction = spec["correction"]
    names = [detail["name"] for detail in correction["Channels"]]
    if (not indices or len(indices) != len(names) or len(set(indices)) != len(indices)
            or len(set(names)) != len(names)):
        raise ValueError("Eye channels must have distinct indices and names with matching counts")
    rate = float(correction["EffectiveSamplingFrequency"])
    onset = float(correction.get("OnsetSeconds", 0))
    if not np.isfinite(rate) or rate <= 0 or not np.isfinite(onset) or onset < 0:
        raise ValueError("Invalid eye-stream rate or onset")
    provenance = sidecar["export_provenance"]["bdf+"]["channels"]
    if len({item["source_label"] for item in provenance}) != len(provenance):
        raise ValueError("Duplicate source labels in export provenance")
    return match, sidecar, indices, correction, {item["source_label"]: item for item in provenance}


def read_eye_channel(reader, idx, detail, provenance, filler_count, rate):
    name = detail["name"]
    labels = reader.getSignalLabels()
    if not isinstance(idx, int) or not 0 <= idx < len(labels):
        raise ValueError(f"Invalid eye-channel index: {idx}")
    label = labels[idx]
    if not channel_label_matches(name, label):
        raise ValueError(f"Sidecar/header channel mismatch: {name} / {label}")
    unit = reader.getPhysicalDimension(idx).strip()
    if name.startswith("pupildiameter") and (detail["units"] != "mm" or unit != "mm"):
        raise ValueError(f"Verify pupil-diameter units for {name}")
    stored_count = int(reader.getNSamples()[idx])
    item = provenance[name]
    count = stored_count - int(item.get("padding_sample_count", 0))
    source = "export_provenance" if "padding_sample_count" in item else "export_provenance (no padding reported)"
    if not filler_count < count <= stored_count:
        raise ValueError(f"Unexpected eye-stream sample count for {name}")
    values = reader.readSignal(idx, 0, count)[filler_count:]
    row = {"name": name, "bdf_label": label, "unit": detail["units"],
           "stored_rate_hz": reader.getSampleFrequency(idx), "effective_rate_hz": rate,
           "stored_samples": stored_count, "usable_samples": len(values),
           "export_padding_removed": stored_count - count,
           "onset_filler_removed": filler_count, "padding_source": source}
    return values, row


def discover_recordings(data_dir, layer="CURATED"):
    if layer not in {"CURATED", "PREPROCESSED"}:
        raise ValueError("layer must be CURATED or PREPROCESSED")
    return sorted(Path(data_dir).glob(f"{layer}/P*/P*_task-*_multimodal.bdf"))
