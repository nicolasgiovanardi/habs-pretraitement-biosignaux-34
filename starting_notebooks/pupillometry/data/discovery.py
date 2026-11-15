"""Find recordings and pair marker-defined trial boundaries."""

from pathlib import Path
import pandas as pd


def discover_recordings(data_dir, layer="CURATED"):
    """Discover every local task in one layer, never duplicate both layers."""
    if layer not in {"CURATED", "PREPROCESSED"}:
        raise ValueError("layer must be CURATED or PREPROCESSED")
    return sorted(Path(data_dir).glob(f"{layer}/P*/P*_task-*_multimodal.bdf"))


def recording_trials(events):
    """Pair known start/end annotations using the repository's marker lookup."""
    lookup = pd.read_csv(Path(__file__).resolve().parents[2] / "markers.csv")
    starts = {int(row["Start Marker"]): row for _, row in lookup.iterrows()}
    ends = {int(row["End Marker"]): int(row["Start Marker"]) for _, row in lookup.iterrows()}
    pending, rows = {}, []
    for event in events.sort_values("time_s").itertuples():
        if pd.isna(event.code):
            continue
        code = event.code
        if code in starts:
            if pending:
                raise ValueError("Overlapping or unclosed trial markers")
            pending[code] = event.time_s
        elif code in ends:
            start_code = ends[code]
            if start_code not in pending:
                raise ValueError(f"Trial end marker {code} has no matching start")
            start = pending.pop(start_code)
            if event.time_s <= start:
                raise ValueError("Trial end must follow its start")
            rows.append({"trial": len(rows) + 1, "start_marker": start_code,
                         "block": starts[start_code]["Emotion or task"],
                         "start_s": start, "end_s": event.time_s})
    if pending:
        raise ValueError("Trial start marker has no matching end")
    return rows
