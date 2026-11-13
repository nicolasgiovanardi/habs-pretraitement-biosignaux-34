"""Detect pupil artefacts with pymovements and expand margins with SciPy."""

import numpy as np
from pymovements.events.detection import blink
from scipy.ndimage import maximum_filter1d


def artefact_mask(t, x, config):
    """Detect blink intervals and expand margins on microsecond timestamps."""
    invalid = ~np.isfinite(x) | (x < config.diameter_min_mm) | (x > config.diameter_max_mm)
    detector_input = x.copy()
    detector_input[invalid] = np.nan
    timestamps_us = np.rint((t - t[0]) * 1_000_000).astype(np.int64)
    events = blink(
        detector_input, timesteps=timestamps_us, delta=config.blink_delta_mm,
        minimum_duration=round(config.blink_min_duration_s * 1_000_000),
        maximum_duration=round(config.blink_max_duration_s * 1_000_000),
        minimum_gap=round(config.blink_merge_gap_s * 1_000_000),
    )
    for onset, offset in events.frame.select("onset", "offset").iter_rows():
        start = np.searchsorted(timestamps_us, onset)
        stop = np.searchsorted(timestamps_us, offset, side="right")
        invalid[start:stop] = True
    radius = int(np.ceil(config.mask_margin_s / np.median(np.diff(t))))
    if radius:
        invalid = maximum_filter1d(invalid, size=2 * radius + 1, mode="constant", cval=0).astype(bool)
    return invalid
