"""Describe retention and residual noise, without claiming detection accuracy.

References (metric motivation, not exact algorithm replication):
Kret & Sjak-Shie (2019), Eqs. 1–3: https://doi.org/10.3758/s13428-018-1075-y
Mathôt & Vilotijević (2023), quality checks: https://doi.org/10.3758/s13428-022-01957-7
PupEyes, missing/artifact/interpolation reports (accessed 2026-11-12):
https://pupeyes.readthedocs.io/en/latest/api.html

We use adjacent finite-pair speeds, not Kret's maximum neighboring speed per
sample. The shared raw threshold, multiplier 6, and percentile summaries are
project choices; rejection uses originally finite samples as its denominator.
"""

import numpy as np

from ..config import EYES, PupilConfig
from ..processing.robust import speed as pupil_speed, speed_threshold
from ..processing.filtering import FILTER_PADLEN
from ..processing.gaps import runs


def quality_summary(recording, cleaned, pipeline, config=PupilConfig()):
    t = cleaned.time_s.to_numpy()
    rows = []
    for eye in EYES:
        original = recording.samples[f"pupildiameter_{eye}"].to_numpy()
        x = cleaned[f"pupildiameter_{eye}"].to_numpy()
        observed = np.isfinite(original)
        flagged = cleaned[f"{eye}_flagged"].to_numpy()
        filled = cleaned[f"{eye}_interpolated"].to_numpy()
        speed = pupil_speed(t, x)
        threshold = speed_threshold(pupil_speed(t, original), config.speed_mad_multiplier)
        rejected = observed & flagged if pipeline != "raw" else np.zeros(len(x), dtype=bool)
        filtering = pipeline == "short_linear_lowpass"
        skipped = sum(stop - start for start, stop in runs(np.isfinite(x))
                      if stop - start <= FILTER_PADLEN) if filtering else 0
        rows.append({"recording": recording.path.stem, "participant": recording.participant,
                     "task": recording.task, "pipeline": pipeline, "eye": eye,
                     "unfiltered_finite_samples": skipped,
                     "filtering_status": ("not_requested" if not filtering else "no_finite_samples"
                                          if not np.isfinite(x).any() else "skipped_short_runs"
                                          if skipped else "applied"),
                     "input_present_fraction": observed.mean(),
                     "flagged_fraction": flagged.mean(),
                     "interpolated_fraction": filled.mean(),
                     "output_present_fraction": np.isfinite(x).mean(),
                     "input_missing_pct": 100 * (~observed).mean(),
                     "output_missing_pct": 100 * (~np.isfinite(x)).mean(),
                     "rejected_observed_pct": (100 * rejected.sum() / observed.sum()
                                               if observed.any() else np.nan),
                     "interpolated_pct": 100 * filled.mean(),
                     "median_abs_speed_mm_s": np.median(speed) if len(speed) else np.nan,
                     "p95_abs_speed_mm_s": np.quantile(speed, 0.95) if len(speed) else np.nan,
                     "speed_outlier_threshold_mm_s": threshold,
                     "speed_outlier_pct": (100 * (speed > threshold).mean()
                                           if len(speed) and np.isfinite(threshold) else np.nan)})
    return rows
