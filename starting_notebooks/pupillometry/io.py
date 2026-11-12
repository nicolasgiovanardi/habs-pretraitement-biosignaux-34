from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np
import pandas as pd
import pyedflib

if __package__ and __package__.startswith("starting_notebooks."):
    from ..bdf_loader import (
        channel_indices,
        channel_label_matches,
        read_record_map,
        record_groups,
    )
else:
    from bdf_loader import channel_indices, channel_label_matches, read_record_map, record_groups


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


def discover_recordings(data_dir, layer="CURATED"):
    """Discover every local task in one layer, never duplicate both layers."""
    if layer not in {"CURATED", "PREPROCESSED"}:
        raise ValueError("layer must be CURATED or PREPROCESSED")
    return sorted(Path(data_dir).glob(f"{layer}/P*/P*_task-*_multimodal.bdf"))


def _recording_metadata(path):
    match = re.fullmatch(r"(P\d+)_day-(\d+)_task-(.+)_multimodal", path.stem)
    if match is None:
        raise ValueError(f"Unexpected recording filename: {path.name}")
    sidecar = read_record_map(path)
    if sidecar is None:
        raise FileNotFoundError(f"Record map not found: {path.with_suffix('.record_map')}")
    specs = [spec for _, spec in record_groups(sidecar)
             if spec.get("correction", {}).get("RecordType", "").lower() == "oculometry"]
    if len(specs) != 1:
        raise ValueError(f"Expected one oculometry stream: {path}")
    spec = specs[0]
    indices = channel_indices(spec)
    correction = spec["correction"]
    rate = float(correction.get("EffectiveSamplingFrequency", correction["SamplingFrequency"]))
    onset = float(correction.get("OnsetSeconds", 0))
    if not np.isfinite(rate) or rate <= 0 or not np.isfinite(onset) or onset < 0:
        raise ValueError("Invalid eye-stream rate or onset")
    provenance = sidecar.get("export_provenance", {}).get("bdf+", {}).get("channels", [])
    return match, sidecar, indices, correction, {item["source_label"]: item for item in provenance}


def _read_eye_channel(reader, idx, detail, provenance, fallback_count, filler_count, rate):
    name = detail["name"]
    label = reader.getSignalLabels()[idx]
    if not channel_label_matches(name, label):
        raise ValueError(f"Sidecar/header channel mismatch: {name} / {label}")
    unit = reader.getPhysicalDimension(idx).strip()
    if name.startswith("pupildiameter") and (detail["units"] != "mm" or unit != "mm"):
        raise ValueError(f"Verify pupil-diameter units for {name}")
    stored_count = int(reader.getNSamples()[idx])
    item = provenance.get(name, {})
    if "padding_sample_count" in item:
        count, source = stored_count - int(item["padding_sample_count"]), "export_provenance"
    elif provenance and name in provenance:
        count, source = stored_count, "export_provenance (no padding reported)"
    else:
        count, source = min(stored_count, fallback_count), "estimated from effective rate"
    if not filler_count < count <= stored_count:
        raise ValueError(f"Unexpected eye-stream sample count for {name}")
    values = reader.readSignal(idx, 0, count)[filler_count:]
    row = {"name": name, "bdf_label": label, "unit": detail["units"],
           "stored_rate_hz": reader.getSampleFrequency(idx), "effective_rate_hz": rate,
           "stored_samples": stored_count, "usable_samples": len(values),
           "export_padding_removed": stored_count - count,
           "onset_filler_removed": filler_count, "padding_source": source}
    return values, row


def load_pupil_recording(path):
    """Read eye channels and annotations; timestamps follow the sidecar estimate."""
    path = Path(path)
    match, sidecar, indices, correction, provenance = _recording_metadata(path)
    rate = float(correction.get("EffectiveSamplingFrequency", correction["SamplingFrequency"]))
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
        fallback_count = round(total * rate / master_rate)
        filler_count = round(onset * rate)
        for idx, detail in zip(indices, correction["Channels"], strict=True):
            values, row = _read_eye_channel(reader, idx, detail, provenance, fallback_count, filler_count, rate)
            columns[detail["name"]] = values
            rows.append(row)
        times, durations, descriptions = reader.readAnnotations()
    if len({len(v) for v in columns.values()}) != 1:
        raise ValueError("Unequal packed channel lengths; exact sample alignment is unknown")
    n = len(next(iter(columns.values())))
    if n < 2:
        raise ValueError("Not enough eye samples")
    samples = pd.DataFrame(columns)
    samples.insert(0, "time_s", np.linspace(onset, end_s, n))
    events = pd.DataFrame({"time_s": times, "duration_s": durations, "description": descriptions})
    events["code"] = pd.to_numeric(events.description, errors="coerce")
    reconstructed_rate = (n - 1) / (end_s - onset)
    info = {"effective_rate_hz": rate, "reconstructed_rate_hz": reconstructed_rate,
            "rate_discrepancy_percent": 100 * (reconstructed_rate / rate - 1),
            "onset_s": onset, "end_s": end_s, "timestamp_source": "estimated from record map",
            "source_nan_counts": {name: provenance.get(name, {}).get("source_nan_count") for name in columns}}
    return PupilRecording(path, match[1], int(match[2]), match[3], samples, pd.DataFrame(rows), events, info)
