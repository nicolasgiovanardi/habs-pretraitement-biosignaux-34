"""Match video trials to ratings and extract pupil and geometry features."""

import numpy as np
import pandas as pd

from .config import EYES, PIPELINES, PupilConfig
from .preprocessing import clean_pupil


def _stats(values, prefix):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return {f"{prefix}_{key}": np.nan for key in ("mean", "sd", "q10", "q90")}
    return {f"{prefix}_mean": values.mean(), f"{prefix}_sd": values.std(),
            f"{prefix}_q10": np.quantile(values, 0.1), f"{prefix}_q90": np.quantile(values, 0.9)}


def build_trial_features(recordings, labels, config=PupilConfig(), pipelines=PIPELINES):
    """Join labels by participant/day/marker pair and preprocess each trial alone.

    Baseline and stimulus samples are processed together, but no later rating
    samples or neighboring trials enter interpolation/filtering. Returns an
    audit row even when a trial is excluded.
    """
    features, audit = [], []
    for rec in recordings:
        if rec.task != "emotion-video":
            continue
        selected = labels[(labels.participant_id == rec.participant) & (labels.day == rec.day)]
        for label in selected.to_dict("records"):
            key = f"{rec.participant}/day-{rec.day}/{int(label['start_marker'])}-{int(label['end_marker'])}"
            base = {"trial_id": key, "recording": rec.path.stem, "participant": rec.participant,
                    "day": rec.day, "video": label["video"], "target": label.get(config.target)}
            start = rec.events.loc[rec.events.code == label["start_marker"], "time_s"].to_numpy()
            stop = rec.events.loc[rec.events.code == label["end_marker"], "time_s"].to_numpy()
            reason = ""
            if len(start) != 1 or len(stop) != 1:
                reason = "missing_or_ambiguous_marker"
            elif stop[0] <= start[0]:
                reason = "nonpositive_trial_duration"
            elif pd.isna(base["target"]):
                reason = "missing_target"
            elif config.exclude_flagged_labels and label.get("flagged_outliers") == 1:
                reason = "flagged_label"
            if reason:
                audit.extend({**base, "pipeline": p, "reason": reason} for p in pipelines)
                continue
            onset, end = float(start[0]), float(stop[0])
            segment = rec.samples[(rec.samples.time_s >= onset - config.baseline_s) &
                                  (rec.samples.time_s < end)].reset_index(drop=True)
            if len(segment) < 2:
                audit.extend({**base, "pipeline": p, "reason": "no_eye_samples"} for p in pipelines)
                continue
            stimulus = segment.time_s.to_numpy() >= onset
            baseline = ~stimulus
            expected_baseline = config.baseline_s * rec.info["reconstructed_rate_hz"]
            for pipeline in pipelines:
                cleaned = clean_pupil(segment, pipeline, config)
                y = cleaned.pupil_mean_mm.to_numpy()
                usable = np.isfinite(y)
                observed = np.column_stack([~cleaned[f"{eye}_flagged"].to_numpy() for eye in EYES]).any(axis=1)
                trial_coverage = usable[stimulus].mean() if stimulus.any() else 0.0
                observed_coverage = observed[stimulus].mean() if stimulus.any() else 0.0
                baseline_coverage = (usable & baseline).sum() / max(expected_baseline, 1)
                observed_baseline = (observed & baseline).sum() / max(expected_baseline, 1)
                reason = ""
                if min(baseline_coverage, observed_baseline) < config.min_baseline_coverage:
                    reason = "insufficient_prestimulus_baseline"
                elif trial_coverage < config.min_trial_coverage or observed_coverage < config.min_observed_coverage:
                    reason = "insufficient_stimulus_coverage"
                report = {**base, "pipeline": pipeline, "reason": reason,
                          "trial_coverage": trial_coverage, "observed_coverage": observed_coverage,
                          "baseline_coverage": baseline_coverage}
                audit.append(report)
                if reason:
                    continue
                baseline_mm = np.median(y[baseline & usable])
                row = {**base, "start_s": onset, "end_s": end,
                       "pipeline": pipeline, "pupil_baseline_mm": baseline_mm}
                row.update(_stats(y[stimulus], "pupil_diameter"))
                row.update(_stats(y[stimulus] - baseline_mm, "pupil_response"))
                good = stimulus & usable
                row["pupil_slope_mm_s"] = np.polyfit(segment.time_s.to_numpy()[good] - onset, y[good], 1)[0]
                for eye in EYES:
                    row[f"quality_{eye}_flagged_fraction"] = cleaned.loc[stimulus, f"{eye}_flagged"].mean()
                    row[f"quality_{eye}_interpolated_fraction"] = cleaned.loc[stimulus, f"{eye}_interpolated"].mean()
                    row.update(_stats(cleaned.loc[stimulus, f"pupildiameter_{eye}"], f"pupil_{eye}"))
                both = cleaned.loc[stimulus, [f"pupildiameter_{eye}" for eye in EYES]].to_numpy()
                row.update(_stats(both[:, 0] - both[:, 1], "pupil_left_minus_right"))
                for col in segment.columns:
                    if col.startswith(("gaze_", "eyeballcenter", "opticalaxis")):
                        row.update(_stats(segment.loc[stimulus, col], f"geometry_{col}"))
                features.append(row)
    table = pd.DataFrame(features)
    if len(table) and table.duplicated(["trial_id", "pipeline"]).any():
        raise ValueError("Duplicate labels for a participant/day/marker pair; resolve before decoding")
    return table, pd.DataFrame(audit)
