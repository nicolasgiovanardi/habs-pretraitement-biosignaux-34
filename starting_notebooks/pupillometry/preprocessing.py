"""Mask pupil artefacts, interpolate short gaps, and filter finite runs."""

import numpy as np
import pandas as pd
from pymovements.events.detection import blink
from scipy.ndimage import maximum_filter1d
from scipy.signal import butter, sosfiltfilt

from .config import EYES, PIPELINES, PupilConfig


def _runs(mask):
    edges = np.diff(np.r_[False, np.asarray(mask, dtype=bool), False].astype(int))
    return zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True)


def _interpolate_short(t, x, max_gap_s):
    """Fill only bounded gaps whose bracketing observations are close enough."""
    result = x.copy()
    filled = np.zeros(len(x), dtype=bool)
    for start, stop in _runs(~np.isfinite(x)):
        if start == 0 or stop == len(x):
            continue
        if t[stop] - t[start - 1] <= max_gap_s + 1e-10:
            result[start:stop] = np.interp(t[start:stop], t[[start - 1, stop]], x[[start - 1, stop]])
            filled[start:stop] = True
    return result, filled


def _blink_mask(t, x, config):
    """Detect blink intervals with pymovements on integer microsecond timestamps."""
    invalid = ~np.isfinite(x) | (x < config.diameter_min_mm) | (x > config.diameter_max_mm)
    detector_input = x.copy()
    detector_input[invalid] = np.nan
    timestamps_us = np.rint((t - t[0]) * 1_000_000).astype(np.int64)
    events = blink(
        detector_input,
        timesteps=timestamps_us,
        delta=config.blink_delta_mm,
        minimum_duration=round(config.blink_min_duration_s * 1_000_000),
        maximum_duration=round(config.blink_max_duration_s * 1_000_000),
        minimum_gap=round(config.blink_merge_gap_s * 1_000_000),
    )
    for onset, offset in events.frame.select("onset", "offset").iter_rows():
        start = np.searchsorted(timestamps_us, onset)
        stop = np.searchsorted(timestamps_us, offset, side="right")
        invalid[start:stop] = True
    return invalid


def _clean_eye(t, x, pipeline, config):
    dt = np.diff(t)
    if len(x) < 2 or np.any(dt <= 0):
        raise ValueError("Need at least two samples with strictly increasing times")
    invalid = _blink_mask(t, x, config)
    radius = int(np.ceil(config.mask_margin_s / np.median(dt)))
    if radius:
        invalid = maximum_filter1d(invalid, size=2 * radius + 1, mode="constant", cval=0).astype(bool)
    y = x.copy()
    filled = np.zeros(len(x), dtype=bool)
    if pipeline != "raw":
        y[invalid] = np.nan
    if pipeline in {"short_linear", "short_linear_lowpass"}:
        y, filled = _interpolate_short(t, y, config.max_gap_s)
    if pipeline == "short_linear_lowpass":
        fs = 1 / np.median(dt)
        if not 0 < config.lowpass_hz < fs / 2:
            raise ValueError("Low-pass cutoff must be between zero and Nyquist")
        sos = butter(2, config.lowpass_hz, fs=fs, output="sos")
        for start, stop in _runs(np.isfinite(y)):
            if stop - start > 9:
                y[start:stop] = sosfiltfilt(sos, y[start:stop], padlen=9)
    return y, invalid, filled


def clean_pupil(frame, pipeline, config=PupilConfig()):
    """Return processed diameter and provenance masks; leave geometry unchanged."""
    if pipeline not in PIPELINES:
        raise ValueError(f"Unknown pipeline: {pipeline}")
    result = pd.DataFrame({"time_s": frame.time_s.to_numpy()})
    for eye in EYES:
        name = f"pupildiameter_{eye}"
        x = frame[name].to_numpy(dtype=float)
        y, invalid, filled = _clean_eye(result.time_s.to_numpy(), x, pipeline, config)
        result[name] = y
        result[f"{eye}_flagged"] = invalid
        result[f"{eye}_interpolated"] = filled
    result["pupil_mean_mm"] = result[[f"pupildiameter_{eye}" for eye in EYES]].mean(axis=1)
    return result
