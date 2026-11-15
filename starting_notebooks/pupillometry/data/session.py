"""Identify export-truncated trials from source boundaries and metadata timing.

HABS: source_start_s/source_end_s are authoritative; requested_* are internal.
Protocol duration defines an expected end, not a measured end annotation.
"""

import json
from pathlib import Path

import numpy as np


def explain_incomplete_trials(trials, recording):
    path = Path(recording)
    session_path = path.with_name(path.stem.split("_task-")[0] + "_metadata.json")
    if not session_path.is_file():
        return trials  # Optional evidence absent: preserve and report the missing marker.
    metadata = json.loads(session_path.read_text())
    segments = [s for s in metadata["dataset_export"]["segments"].values() if s["file"] == path.name]
    if len(segments) != 1:
        raise ValueError(f"{path}: expected one matching source segment in {session_path}")
    segment = segments[0]
    start, end = segment["source_start_s"], segment["source_end_s"]
    origin, source_origin = segment["metadata_time_origin_s"], segment["source_time_origin_s"]
    if not np.isfinite([start, end, origin, source_origin]).all() or end <= start:
        raise ValueError(f"{path}: invalid source segment timing")
    if not np.isclose(start, source_origin, atol=.002, rtol=0):
        raise ValueError(f"{path}: source origin differs from recording start")
    tolerance = .002 + segment["alignment_max_residual_s"]
    for trial in trials:
        if trial["marker_status"] != "missing_end":
            continue
        matches = [e for e in metadata["events"] if e["marker_id"] == trial["start_marker"]
                   and abs(e["onset_s"] - origin - trial["start_s"]) <= tolerance]
        if len(matches) > 1:
            raise ValueError(f"{path}: ambiguous metadata event for marker {trial['start_marker']}")
        if not matches or matches[0]["duration_s"] is None:
            continue
        event = matches[0]
        duration = event["duration_s"]
        if not np.isfinite(duration) or duration <= 0:
            raise ValueError(f"{path}: invalid metadata event duration")
        trial.update(expected_end_s=event["onset_s"] - origin + duration,
                     source_segment_end_s=end - source_origin,
                     boundary_source=f"session_metadata:{event['duration_source']}")
        if trial["expected_end_s"] > trial["source_segment_end_s"] + tolerance:
            trial["marker_status"] = "truncated_by_export"
    return trials
