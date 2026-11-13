"""Artificial-gap validation against held-out observations, not true blink data.

MAE/RMSE are computed by sklearn, only on hidden samples. Eligible segments
pass the existing mask and raw speed diagnostic; observed noise remains in
the reference. This project protocol is not a published clinical benchmark.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

from .config import ReconstructionConfig, EYES, PupilConfig
from .processing.filtering import lowpass
from .processing.gaps import interpolate_short, runs
from .processing.pipeline import clean_eye
from .processing.robust import speed, speed_threshold


def hide_gaps(t, valid, duration, settings):
    width = max(1, round(duration / np.median(np.diff(t))))
    hidden = np.zeros(len(t), dtype=bool)
    if width + 2 > len(t):
        return hidden
    windows = np.convolve(valid.astype(int), np.ones(width + 2, dtype=int), mode="valid")
    candidates = np.flatnonzero(windows == width + 2) + 1
    count = 0
    for start in np.random.default_rng(settings.seed).permutation(candidates):
        if hidden[start - 1:start + width + 1].any():
            continue
        hidden[start:start + width] = True
        count += 1
        if count == settings.max_gaps:
            break
    return hidden


def reconstruction_error(reference, estimate, hidden):
    scored = hidden & np.isfinite(estimate)
    n_hidden, n_scored = int(hidden.sum()), int(scored.sum())
    return {
        "hidden_samples": n_hidden, "scored_samples": n_scored,
        "reconstructed_fraction": n_scored / n_hidden if n_hidden else np.nan,
        "mae_mm": mean_absolute_error(reference[scored], estimate[scored]) if n_scored else np.nan,
        "rmse_mm": root_mean_squared_error(reference[scored], estimate[scored]) if n_scored else np.nan,
        "status": ("no_eligible_gaps" if not n_hidden else "not_reconstructed" if not n_scored
                   else "ok" if n_scored == n_hidden else "partial_reconstruction"),
    }


def evaluate_reconstruction(recording, config=PupilConfig(), settings=ReconstructionConfig()):
    """Use identical hidden gaps for interpolation and interpolation + low-pass."""
    t = recording.samples.time_s.to_numpy()
    rows = []
    for eye in EYES:
        raw = recording.samples[f"pupildiameter_{eye}"].to_numpy(dtype=float)
        base, _, _ = clean_eye(t, raw, "mask_only", config)
        valid = np.isfinite(base)
        limit = speed_threshold(speed(t, raw), config.speed_mad_multiplier)
        pairs = np.abs(np.diff(raw) / np.diff(t)) <= limit
        valid[:-1] &= pairs
        valid[1:] &= pairs
        for duration in settings.gap_durations_s:
            hidden = hide_gaps(t, valid, duration, settings)
            damaged = base.copy()
            damaged[hidden] = np.nan
            reconstructed, _ = interpolate_short(t, damaged, config.max_gap_s)
            estimates = {"short_linear": reconstructed,
                         "short_linear_lowpass": lowpass(t, reconstructed, config.lowpass_hz)}
            intervals = list(runs(hidden))
            spans = [t[stop] - t[start - 1] for start, stop in intervals]
            for pipeline, estimate in estimates.items():
                rows.append({"recording": recording.path.stem, "participant": recording.participant,
                             "task": recording.task, "eye": eye, "pipeline": pipeline,
                             "gap_duration_s": duration, "gaps": len(intervals), "seed": settings.seed,
                             "median_bracket_duration_s": np.median(spans) if spans else np.nan,
                             **reconstruction_error(raw, estimate, hidden)})
    return pd.DataFrame(rows)
