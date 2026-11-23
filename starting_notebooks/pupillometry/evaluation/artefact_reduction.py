"""Per-recording metrics for all nine masking methods.

Extreme raw-speed episodes are a shared *proxy*, not artifact ground truth.
A high rejection rate alone cannot establish cleaning quality.
"""
import numpy as np

from ..config import EYES
from ..processing.robust import speed, speed_threshold
from .pillars import window_availability


def jump_coverage(t, x, threshold, removed):
    finite = np.isfinite(x)
    edges = finite[:-1] & finite[1:]
    jumps = np.zeros(len(t) - 1, dtype=bool)
    if np.isfinite(threshold):
        difference = np.diff(x)
        jumps[edges] = np.abs(difference[edges] / np.diff(t)[edges]) > threshold
    starts = np.flatnonzero(jumps & ~np.r_[False, jumps[:-1]])
    stops = np.flatnonzero(jumps & ~np.r_[jumps[1:], False]) + 1
    intact = ~(removed[:-1] | removed[1:])
    prefix = np.r_[0, intact.cumsum()]
    covered = int(np.count_nonzero(prefix[starts] == prefix[stops]))
    total = len(starts)
    return total, covered, (100 * covered / total if total else np.nan)


def discontinuities(t, x, threshold):
    """Adjacent finite-pair speed episodes per minute of usable pair exposure."""
    dt = np.diff(t)
    pairs = np.isfinite(x[:-1]) & np.isfinite(x[1:])
    exposure = dt[pairs].sum()
    jumps = np.zeros(len(dt), dtype=bool)
    if np.isfinite(threshold):
        jumps[pairs] = np.abs(np.diff(x)[pairs] / dt[pairs]) > threshold
    count = int(np.count_nonzero(jumps & ~np.r_[False, jumps[:-1]]))
    ok = exposure > 0 and np.isfinite(threshold)
    return dict(
        residual_discontinuities=count if ok else np.nan,
        residual_discontinuity_rate_per_min=60 * count / exposure if ok else np.nan,
        evaluated_pair_duration_s=exposure,
    )


def quality_summary(recording, cleaned, pipeline, config):
    t = cleaned.time_s.to_numpy(dtype=float)
    rows = []
    for eye in EYES:
        original = recording.samples[f"pupildiameter_{eye}"].to_numpy(dtype=float)
        output = cleaned[f"pupildiameter_{eye}"].to_numpy(dtype=float)
        observed = np.isfinite(original)
        retained = observed & np.isfinite(output)
        removed = observed & ~retained
        raw_speed = speed(t, original)
        output_speed = speed(t, output)
        threshold = speed_threshold(raw_speed, config.speed_mad_multiplier)
        total, covered, pct = jump_coverage(t, original, threshold, removed)
        n = int(observed.sum())
        k = int(retained.sum())
        rows.append(dict(
            recording=recording.path.stem,
            participant=recording.participant,
            task=recording.task,
            method=pipeline, eye=eye,
            observed_samples=n, retained_samples=k,
            retained_pct=100 * k / n if n else np.nan,
            raw_jump_episodes=total, covered_jump_episodes=covered,
            jump_coverage_pct=pct,
            **discontinuities(t, output, threshold),
            **window_availability(t, np.isfinite(output)),
            input_present_fraction=float(observed.mean()),
            flagged_fraction=float(cleaned[f"{eye}_flagged"].mean()),
            interpolated_fraction=float(cleaned[f"{eye}_interpolated"].mean()),
            output_present_fraction=float(np.isfinite(output).mean()),
            input_missing_pct=100 * (~observed).mean(),
            output_missing_pct=100 * (~np.isfinite(output)).mean(),
            rejected_observed_pct=100 * (n-k) / n if n else np.nan,
            unchanged_retained_pct=(100 * np.mean(output[retained] == original[retained])
                                    if k else np.nan),
            median_abs_speed_mm_s=float(np.median(output_speed)) if len(output_speed) else np.nan,
            p95_abs_speed_mm_s=float(np.quantile(output_speed, 0.95))
                               if len(output_speed) else np.nan,
            speed_outlier_threshold_mm_s=threshold,
            speed_outlier_pct=(100 * (output_speed > threshold).mean()
                               if len(output_speed) and np.isfinite(threshold) else np.nan),
        ))
    return rows
