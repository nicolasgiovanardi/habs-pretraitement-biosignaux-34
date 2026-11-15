"""Per-video pupil features and strict joins to participant/day/marker ratings."""

import numpy as np
import pandas as pd

from ..config import EYES, PIPELINES, PupilConfig
from ..processing.pipeline import clean_pupil
from .discovery import recording_trials
from .loader import load_pupil_recording

FEATURES = tuple(f"{eye}_{stat}" for eye in EYES for stat in ("mean", "std", "q10", "q90", "slope"))
KEYS = ["participant", "day", "start_marker", "end_marker"]


def pupil_features(path, config=PupilConfig()):
    rec = load_pupil_recording(path)
    trials = recording_trials(rec.events, path)
    t = rec.samples.time_s.to_numpy()
    rows = []
    for pipeline in PIPELINES:
        frame = clean_pupil(rec.samples, pipeline, config)
        for trial in trials:
            inside = (t >= trial["start_s"]) & (t < trial["end_s"])
            complete = t[0] <= trial["start_s"] and t[-1] + np.median(np.diff(t)) >= trial["end_s"]
            row = {"recording": path.stem, "participant": rec.participant, "day": rec.day,
                   "pipeline": pipeline, **trial,
                   "complete": bool(complete and trial["marker_status"] == "ok"), "coverage": 1.0}
            for eye in EYES:
                x = frame[f"pupildiameter_{eye}"].to_numpy()[inside]
                finite = np.isfinite(x)
                row["coverage"] = min(row["coverage"], finite.mean() if len(x) else 0.)
                values, times = x[finite], t[inside][finite]
                stats = dict.fromkeys(("mean", "std", "q10", "q90", "slope"), np.nan)
                if len(values) >= 2:
                    centered = times - times.mean()
                    stats.update(mean=values.mean(), std=values.std(),
                                 q10=np.quantile(values, .1), q90=np.quantile(values, .9),
                                 slope=np.dot(centered, values - values.mean()) / np.dot(centered, centered))
                row.update({f"{eye}_{key}": value for key, value in stats.items()})
            rows.append(row)
    return pd.DataFrame(rows)


def align_labels(features, labels, config=PupilConfig()):
    """Keep a common eligible trial set across pipelines; record every exclusion."""
    labels = labels.rename(columns={"participant_id": "participant"}).copy()
    labels = labels[labels.participant.isin(features.participant.unique())]
    required = KEYS + ["video", "rating_arousal", "rating_valence"]
    labels = labels[required]
    if labels[KEYS + ["video"]].isna().any().any() or labels.duplicated(KEYS).any():
        raise ValueError("Labels require unique, populated participant/day/start/end/video keys")
    data = features.merge(labels, on=KEYS, how="left", validate="many_to_one", indicator=True)
    if data[data.marker_status.eq("ok")].duplicated(KEYS + ["pipeline"]).any():
        raise ValueError("Multiple recording trials match the same label key and pipeline")
    data["exclusion"] = ""
    data.loc[data._merge != "both", "exclusion"] = "no_matching_label"
    data.loc[~data.complete | (data.coverage < 1 - config.max_trial_missing_fraction),
             "exclusion"] = "incomplete_or_low_coverage"
    missing = ~np.isfinite(data[["rating_arousal", "rating_valence"]].to_numpy(dtype=float)).all(axis=1)
    data.loc[(data._merge == "both") & missing, "exclusion"] = "missing_rating"
    data.loc[data.marker_status.ne("ok"), "exclusion"] = data.marker_status
    counts = data.groupby(KEYS).pipeline.transform("nunique")
    bad = data.groupby(KEYS).exclusion.transform(lambda s: s.ne("").any()) | (counts != len(PIPELINES))
    data.loc[bad & data.exclusion.eq(""), "exclusion"] = "excluded_in_other_pipeline"
    return data.drop(columns="_merge")
