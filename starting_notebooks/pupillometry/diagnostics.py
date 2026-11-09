"""Measure sample retention and recovery of deliberately hidden samples."""

import numpy as np
import pandas as pd

from .config import EYES, PIPELINES, PupilConfig
from .preprocessing import _clean_eye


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


def reconstruction_check(recordings, config=PupilConfig(), repeats=8, seed=42, rng=None):
    """Remove known observed samples and report error AND recovered coverage.

    The reference is an observed smooth interval, not physiological ground truth.
    Every pipeline sees the same deterministic test gaps. A zero recovery rate
    has undefined RMSE, rather than a misleading zero error.
    """
    rng = np.random.default_rng(seed) if rng is None else rng
    results = []
    for rec in recordings:
        t = rec.samples.time_s.to_numpy()
        x = rec.samples.pupildiameter_left.to_numpy()
        _, bad, _ = _clean_eye(t, x, "mask_only", config)
        fs = rec.info["reconstructed_rate_hz"]
        margin = max(10, round(fs))
        for gap_s in (0.05, 0.15, 0.4):
            n_gap = max(1, round(gap_s * fs))
            if len(x) <= 2 * margin + n_gap:
                continue
            candidates = np.arange(margin, len(x) - margin - n_gap)
            rng.shuffle(candidates)
            accepted = 0
            for start in candidates:
                lo, hi = start - margin, start + n_gap + margin
                if bad[lo:hi].any():
                    continue
                local_t = t[lo:hi]
                local_x = x[lo:hi].copy()
                reference = local_x[margin:margin + n_gap].copy()
                local_x[margin:margin + n_gap] = np.nan
                for pipeline in PIPELINES:
                    repaired, _, _ = _clean_eye(local_t, local_x, pipeline, config)
                    recovered = repaired[margin:margin + n_gap]
                    good = np.isfinite(recovered)
                    results.append({"recording": rec.path.stem, "participant": rec.participant,
                                    "pipeline": pipeline, "gap_s": gap_s, "repeat": accepted,
                                    "recovered_fraction": good.mean(),
                                    "rmse_mm": np.sqrt(np.mean((recovered[good] - reference[good]) ** 2))
                                    if good.any() else np.nan})
                accepted += 1
                if accepted == repeats:
                    break
    return pd.DataFrame(results)
