"""
Explore P001 from the HABS multimodal EEG emotion dataset.
Prints everything needed to design the loader: channels, sampling rates,
events/markers, metadata structure and label columns.

Run:  python explore_p001.py > p001_report.txt
Then send p001_report.txt.
"""
import json
from pathlib import Path

import mne
import pandas as pd

DATA = Path.home() / "data"
P = DATA / "PREPROCESSED" / "P001"
mne.set_log_level("WARNING")


def section(title):
    print("\n" + "=" * 80 + f"\n{title}\n" + "=" * 80)


# ---------- 1. Tables ----------
section("labels_train.csv")
labels = pd.read_csv(DATA / "labels_train.csv", na_values=["TESTSUBJECT"])
print("shape:", labels.shape)
print("columns:", list(labels.columns))
print(labels.head(5).to_string())
p1 = labels[labels.iloc[:, 0].astype(str).str.contains("P001")]
print(f"\nrows for P001: {len(p1)}")
print(p1.head(10).to_string())

section("markers.csv")
markers = pd.read_csv(DATA / "markers.csv")
print("shape:", markers.shape)
print("columns:", list(markers.columns))
print(markers.head(15).to_string())

section("participants_train.csv")
parts = pd.read_csv(DATA / "participants_train.csv", na_values=["TESTSUBJECT"])
print("columns:", list(parts.columns))
print(parts.head(3).to_string())


# ---------- 2. Metadata JSON ----------
def describe(obj, depth=0, max_depth=3):
    pad = "  " * depth
    if depth > max_depth:
        return
    if isinstance(obj, dict):
        for k, v in list(obj.items())[:25]:
            kind = type(v).__name__
            extra = f" (len {len(v)})" if isinstance(v, (list, dict)) else f" = {str(v)[:80]}"
            print(f"{pad}{k}: {kind}{extra}")
            if isinstance(v, (dict, list)):
                describe(v, depth + 1, max_depth)
    elif isinstance(obj, list) and obj:
        print(f"{pad}[0]:")
        describe(obj[0], depth + 1, max_depth)


for meta_file in sorted(P.glob("*_metadata.json")):
    section(f"METADATA: {meta_file.name}")
    with open(meta_file) as f:
        meta = json.load(f)
    describe(meta)


# ---------- 3. Record maps + BDF files ----------
for bdf in sorted(P.glob("*.bdf")):
    rmap = bdf.with_suffix(".record_map")
    section(f"RECORD MAP: {rmap.name}")
    if rmap.exists():
        text = rmap.read_text(errors="replace")
        print(text[:3000] + ("\n... [truncated]" if len(text) > 3000 else ""))

    section(f"BDF: {bdf.name}")
    try:
        raw = mne.io.read_raw_bdf(bdf, preload=False)
        info = raw.info
        print(f"n_channels: {len(raw.ch_names)}")
        print(f"sfreq: {info['sfreq']} Hz")
        print(f"duration: {raw.times[-1]:.1f} s ({raw.times[-1] / 60:.1f} min)")
        print("channel names:", raw.ch_names)
        types = raw.get_channel_types()
        print("channel types:", pd.Series(types).value_counts().to_dict())
        print(f"annotations: {len(raw.annotations)}")
        if len(raw.annotations):
            ann = raw.annotations.to_data_frame()
            print(ann.head(15).to_string())
            print("unique descriptions (first 30):",
                  list(pd.unique(raw.annotations.description))[:30])
        stim = [c for c in raw.ch_names if "status" in c.lower() or "trig" in c.lower()]
        if stim:
            ev = mne.find_events(raw, stim_channel=stim[0], shortest_event=1)
            print(f"events from {stim[0]}: {len(ev)}; first codes: {ev[:15, 2].tolist()}")
    except Exception as e:
        print("Could not read with MNE:", repr(e))

print("\nDone.")
