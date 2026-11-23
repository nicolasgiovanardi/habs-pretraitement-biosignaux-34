"""Validate and read only the eye channels used by this project."""

import re

import numpy as np

import json
from pathlib import Path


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
