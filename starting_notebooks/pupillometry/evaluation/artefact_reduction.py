"""Observed-sample retention and raw-speed diagnostics (not artifact ground truth).

The shared speed-defined jump episodes are a proxy; independent artifact
annotation is required for claims of detection performance.
"""

import numpy as np

from ..config import EYES, PupilConfig
from ..processing.robust import speed as pupil_speed, speed_threshold


def sample_coverage(original, output, flagged, interpolated, pipeline):
    observed = np.isfinite(original)
    retained = observed & np.isfinite(output) & ~interpolated
    if pipeline != "raw":
        retained &= ~flagged
    return {
        "retained_observed_coverage_pct": 100 * retained.mean(),
        "unchanged_retained_pct": (100 * np.mean(output[retained] == original[retained])
                                   if retained.any() else np.nan),
        "final_available_coverage_pct": 100 * np.isfinite(output).mean(),
        "observed_retention_pct": (100 * retained.sum() / observed.sum()
                                   if observed.any() else np.nan),
    }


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
        rows.append({"recording": recording.path.stem, "participant": recording.participant,
                     "task": recording.task, "pipeline": pipeline, "eye": eye,
                     **sample_coverage(original, x, flagged, filled, pipeline),
                     **discontinuities(t, x, threshold),
                     **jump_coverage(t, original, threshold, rejected | filled | ~np.isfinite(x)),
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


def jump_coverage(t, original, threshold, removed):
    """An episode is covered if every above-threshold edge loses an endpoint."""
    finite = np.isfinite(original)
    jumps = np.zeros(len(t) - 1, dtype=bool)
    pairs = finite[:-1] & finite[1:]
    jumps[pairs] = np.abs(np.diff(original)[pairs] / np.diff(t)[pairs]) > threshold
    starts = np.flatnonzero(jumps & ~np.r_[False, jumps[:-1]])
    stops = np.flatnonzero(jumps & ~np.r_[jumps[1:], False]) + 1
    kept_edges = ~(removed[:-1] | removed[1:])
    cumulative = np.r_[0, kept_edges.cumsum()]
    covered = np.count_nonzero(cumulative[stops] == cumulative[starts])
    return {"raw_jump_episodes": len(starts), "covered_jump_episodes": covered,
            "jump_episode_coverage_pct": 100 * covered / len(starts) if len(starts) else np.nan}


def discontinuities(t, x, threshold):
    """Count contiguous above-threshold speed episodes, never across gaps.

    Rate denominator is adjacent finite-pair exposure, not total wall time.
    Threshold is shared from raw data; this is a suspicious-jump diagnostic.
    """
    dt = np.diff(t)
    pairs = np.isfinite(x[:-1]) & np.isfinite(x[1:])
    exposure = dt[pairs].sum()
    jumps = np.zeros(len(dt), dtype=bool)
    jumps[pairs] = np.abs(np.diff(x)[pairs] / dt[pairs]) > threshold
    count = int(np.count_nonzero(jumps & ~np.r_[False, jumps[:-1]]))
    defined = exposure > 0 and np.isfinite(threshold)
    return {"residual_discontinuities": count if defined else np.nan,
            "residual_discontinuity_rate_per_min": 60 * count / exposure if defined else np.nan,
            "evaluated_pair_duration_s": exposure}
