"""Time-aware pupil-loss and abrupt-change blink masking.

The candidate rule follows the documented pymovements 0.28.0 blink
algorithm (MIT licensed, pymovements Project Authors). Implemented here
because its gap merger uses sample counts even with timestamp inputs.
"""
import numpy as np
from scipy.ndimage import maximum_filter1d


def blink_candidates(pupil, delta=None):
    """Flag missing/zero values and later samples of abrupt differences.

    With no explicit delta, estimate 5 * Q95 of finite, nonzero absolute
    differences. With no such differences, skip the abrupt-change rule.
    """
    pupil = np.asarray(pupil, dtype=float)
    candidate = ~np.isfinite(pupil) | (pupil == 0)
    diff = np.abs(np.diff(pupil, prepend=np.nan))
    valid = diff[np.isfinite(diff) & (diff > 0)]
    if delta is None and valid.size:
        delta = 5. * np.quantile(valid, .95)
    if delta is not None:
        candidate |= np.isfinite(diff) & (diff > delta)
    return candidate


def contiguous_runs(mask):
    """Return half-open intervals of consecutive True samples."""
    transitions = np.diff(np.r_[False, mask, False].astype(np.int8))
    return zip(np.flatnonzero(transitions == 1), np.flatnonzero(transitions == -1))


def merge_blink_candidates(candidate, timestamps_us, gap_us):
    """Absorb a bounded gap [a,b) if t[b]-t[a] <= gap_us.

    The duration is the elapsed time from the first unflagged sample to
    the next flagged sample (right-open interval). Require two adjacent
    candidate samples on each side, as in the upstream algorithm.
    """
    merged = np.asarray(candidate, dtype=bool).copy()
    if gap_us <= 0:
        return merged
    n = len(merged)
    for a,b in contiguous_runs(~merged):
        if a < 2 or b+2 > n:
            continue
        if (timestamps_us[b]-timestamps_us[a] <= gap_us
                and merged[a-2:a].all() and merged[b:b+2].all()):
            merged[a:b] = True
    return merged


def blink_mask(pupil, timestamps_us, config):
    """Return accepted blink candidates, with endpoint-span duration in us."""
    candidate = blink_candidates(pupil, config.blink_delta_mm)
    merged = merge_blink_candidates(candidate, timestamps_us,
                                    round(config.blink_merge_gap_s*1_000_000))
    minimum = round(config.blink_min_duration_s*1_000_000)
    maximum = round(config.blink_max_duration_s*1_000_000)
    result = np.zeros(len(merged), dtype=bool)
    for a,b in contiguous_runs(merged):
        duration = timestamps_us[b-1]-timestamps_us[a]
        if minimum <= duration <= maximum:
            result[a:b] = True
    return result


def artefact_mask(t, x, config):
    """Detect blink intervals; always retain range/nonfinite masking and padding."""
    invalid = ~np.isfinite(x) | (x < config.diameter_min_mm) | (x > config.diameter_max_mm)
    detector_input = x.copy()
    detector_input[invalid] = np.nan
    timestamps_us = np.rint((t-t[0])*1_000_000).astype(np.int64)
    invalid |= blink_mask(detector_input, timestamps_us, config)
    # Preserve the historical sample-based approximate 20-ms padding rule.
    radius = int(np.ceil(config.mask_margin_s/np.median(np.diff(t)))) if len(t)>1 else 0
    if radius:
        invalid = maximum_filter1d(invalid, size=2*radius+1, mode="constant", cval=0).astype(bool)
    return invalid
