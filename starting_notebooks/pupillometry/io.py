"""Discover BDF recordings and read eye samples with sidecar metadata."""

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


def discover_recordings(data_dir, layer="CURATED"):
    """Discover every local task in one layer, never duplicate both layers."""
    if layer not in {"CURATED", "PREPROCESSED"}:
        raise ValueError("layer must be CURATED or PREPROCESSED")
    return sorted(Path(data_dir).glob(f"{layer}/P*/P*_task-*_multimodal.bdf"))


def load_pupil_recording(path):
    """Read just the 16 oculometry channels, restoring names from the sidecar.

    Known terminal export padding is removed. The remaining packed samples are
    distributed between the documented onset and recording end, following the
    repository loader's reconstruction convention. Missing original timestamps
    cannot be recovered; do not interpret this as precise drift correction.
    """
    path = Path(path)
    match = re.fullmatch(r"(P\d+)_day-(\d+)_task-(.+)_multimodal", path.stem)
    if match is None:
        raise ValueError(f"Unexpected recording filename: {path.name}")
    sidecar = json.loads(path.with_suffix(".record_map").read_text())
    specs = [spec for stream in sidecar["stream_map"].values()
             for spec in stream.values()
             if spec.get("correction", {}).get("RecordType", "").lower() == "oculometry"]
    if len(specs) != 1:
        raise ValueError(f"Expected one oculometry stream: {path}")
    spec = specs[0]
    correction = spec["correction"]
    indices = spec.get("channel_indices")
    if indices is None:
        first, last = spec["channel_ranges"]
        indices = list(range(first, last + 1))
    details = correction["Channels"]
    effective_rate = float(correction.get("EffectiveSamplingFrequency", correction["SamplingFrequency"]))
    onset = float(correction.get("OnsetSeconds", 0))
    if not np.isfinite(effective_rate) or effective_rate <= 0 or not np.isfinite(onset) or onset < 0:
        raise ValueError("Invalid eye-stream rate or onset")
    provenance = sidecar.get("export_provenance", {}).get("bdf+", {}).get("channels", [])
    provenance = {item["source_label"]: item for item in provenance}
    columns, rows = {}, []
    with pyedflib.EdfReader(str(path)) as reader:
        master_rate = max(reader.getSampleFrequencies())
        total = sidecar.get("TotalSamples")
        if not isinstance(total, int) or total <= 1:
            raise ValueError("A positive TotalSamples is needed to exclude BDF record padding")
        end_s = (total - 1) / master_rate
        if onset >= end_s:
            raise ValueError("Eye-stream onset is beyond the recording end")
        labels = reader.getSignalLabels()
        fallback_count = round(total * effective_rate / master_rate)
        filler_count = round(onset * effective_rate)
        for idx, detail in zip(indices, details, strict=True):
            name = detail["name"]
            if labels[idx] != name and not (len(labels[idx]) == 16 and name.startswith(labels[idx])):
                raise ValueError(f"Sidecar/header channel mismatch: {name} / {labels[idx]}")
            header_unit = reader.getPhysicalDimension(idx).strip()
            if name.startswith("pupildiameter") and (detail["units"] != "mm" or header_unit != "mm"):
                raise ValueError(f"Verify pupil-diameter units for {name}")
            stored_count = int(reader.getNSamples()[idx])
            item = provenance.get(name, {})
            if "padding_sample_count" in item:
                count = stored_count - int(item["padding_sample_count"])
                padding_source = "export_provenance"
            elif provenance and name in provenance:
                # This export omits padding_sample_count when no padding exists.
                count = stored_count
                padding_source = "export_provenance (no padding reported)"
            else:
                count = min(stored_count, fallback_count)
                padding_source = "estimated from effective rate"
            if not filler_count < count <= stored_count:
                raise ValueError(f"Unexpected eye-stream sample count for {name}")
            values = reader.readSignal(idx, 0, count)[filler_count:]
            columns[name] = values
            rows.append({"name": name, "bdf_label": labels[idx], "unit": detail["units"],
                         "stored_rate_hz": reader.getSampleFrequency(idx),
                         "effective_rate_hz": effective_rate, "stored_samples": stored_count,
                         "usable_samples": len(values), "export_padding_removed": stored_count - count,
                         "onset_filler_removed": filler_count, "padding_source": padding_source})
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
    info = {"effective_rate_hz": effective_rate, "reconstructed_rate_hz": reconstructed_rate,
            "rate_discrepancy_percent": 100 * (reconstructed_rate / effective_rate - 1),
            "onset_s": onset, "end_s": end_s, "timestamp_source": "estimated from record map",
            "source_nan_counts": {name: provenance.get(name, {}).get("source_nan_count") for name in columns}}
    return PupilRecording(path, match[1], int(match[2]), match[3], samples, pd.DataFrame(rows), events, info)
