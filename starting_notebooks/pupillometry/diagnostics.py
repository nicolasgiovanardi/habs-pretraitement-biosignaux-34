"""Summarize sample coverage and median absolute pupil-change speed."""

import numpy as np

from .config import EYES


def quality_summary(recording, cleaned, pipeline):
    rows = []
    for eye in EYES:
        original = recording.samples[f"pupildiameter_{eye}"].to_numpy()
        x = cleaned[f"pupildiameter_{eye}"].to_numpy()
        good_pairs = np.isfinite(x[:-1]) & np.isfinite(x[1:])
        slope = np.abs(np.diff(x) / np.diff(cleaned.time_s))
        rows.append({"recording": recording.path.stem, "participant": recording.participant,
                     "task": recording.task, "pipeline": pipeline, "eye": eye,
                     "input_present_fraction": np.isfinite(original).mean(),
                     "flagged_fraction": cleaned[f"{eye}_flagged"].mean(),
                     "interpolated_fraction": cleaned[f"{eye}_interpolated"].mean(),
                     "output_present_fraction": np.isfinite(x).mean(),
                     "median_abs_speed_mm_s": np.median(slope[good_pairs]) if good_pairs.any() else np.nan})
    return rows
