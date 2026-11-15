"""Find recordings and pair marker-defined trial boundaries."""

from pathlib import Path
import warnings
import pandas as pd
from .session import explain_incomplete_trials


def discover_recordings(data_dir, layer="CURATED"):
    """Discover every local task in one layer, never duplicate both layers."""
    if layer not in {"CURATED", "PREPROCESSED"}:
        raise ValueError("layer must be CURATED or PREPROCESSED")
    return sorted(Path(data_dir).glob(f"{layer}/P*/P*_task-*_multimodal.bdf"))


def trial_boundary(marker, start, end, status, lookup):
    spec = lookup[marker]
    return {"start_marker": marker, "end_marker": int(spec["End Marker"]),
            "block": spec["Emotion or task"], "start_s": start, "end_s": end,
            "marker_status": status}


def recording_trials(events, recording):
    """Pair known markers; retain incomplete trials with missing boundaries."""
    lookup = pd.read_csv(Path(__file__).resolve().parents[2] / "markers.csv")
    starts = {int(row["Start Marker"]): row for _, row in lookup.iterrows()}
    ends = {int(row["End Marker"]): int(row["Start Marker"]) for _, row in lookup.iterrows()}
    pending, rows = None, []
    for event in events.sort_values("time_s").itertuples():
        if pd.isna(event.code):
            continue
        code = event.code
        if code in starts:
            if pending is not None:
                rows.append(trial_boundary(*pending, float("nan"), "missing_end", starts))
            pending = (code, event.time_s)
        elif code in ends:
            start_code = ends[code]
            if pending is None or pending[0] != start_code:
                rows.append(trial_boundary(start_code, float("nan"), event.time_s, "missing_start", starts))
                continue
            status = "ok" if event.time_s > pending[1] else "nonpositive_duration"
            rows.append(trial_boundary(start_code, pending[1], event.time_s, status, starts))
            pending = None
    if pending is not None:
        rows.append(trial_boundary(*pending, float("nan"), "missing_end", starts))
    rows = explain_incomplete_trials(rows, recording)
    for number, row in enumerate(rows, 1):
        row["trial"] = number
        if row["marker_status"] != "ok":
            message = (f"{recording}: marker {row['start_marker']}/{row['end_marker']} "
                       f"at {row['start_s']}–{row['end_s']} s: {row['marker_status']}")
            if row["marker_status"] == "truncated_by_export":
                print(message, flush=True)
            else:
                warnings.warn(message, RuntimeWarning, stacklevel=2)
    return rows
