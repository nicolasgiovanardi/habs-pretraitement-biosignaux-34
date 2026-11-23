"""Independent competitor masks: direct interocular discrepancy, robust LOESS,
and the Kret--Sjak-Shie (2019) *rejection stages* adapted to the HABS format.

The published MATLAB program also performs interpolation, resampling and
smoothing. This package deliberately compares *masking only* to avoid scoring
filled samples as retained physiological measurements.
"""
import numpy as np
import pandas as pd
from scipy.ndimage import correlate1d
from scipy.stats import median_abs_deviation

from .robust import dilation_speed_outliers


def _loess_pass(t, x, valid, weights, span_s):
    """Local-linear tricube weighted least squares, fast for uniform grids.

    The irregular-time fallback uses exact timestamps and bounded-size chunks.
    No fitted value is returned at positions without an identifiable local
    regression. The original observations are never modified.
    """
    n = len(t)
    y = np.full(n, np.nan, dtype=float)
    if n < 5 or valid.sum() < 5:
        return y
    dt = float(np.median(np.diff(t)))
    half = span_s / 2
    radius = min(n - 1, max(3, int(np.ceil(half / dt))))
    offsets = np.arange(-radius, radius + 1)
    good = valid & np.isfinite(x)
    xv = np.where(good, x, 0.)
    weighted = good.astype(float) * weights

    if np.allclose(np.diff(t), dt, rtol=1e-6, atol=1e-9):
        d = offsets * dt
        z = np.clip(np.abs(d) / half, 0, 1)
        kernel = (1. - z**3)**3
        kernel[z >= 1] = 0.
        def conv(a, k):
            return correlate1d(a, k.astype(float), mode="constant", cval=0.)
        s0 = conv(weighted, kernel)
        s1 = conv(weighted, kernel*d)
        s2 = conv(weighted, kernel*d*d)
        q0 = conv(weighted*xv, kernel)
        q1 = conv(weighted*xv, kernel*d)
        count = conv(good.astype(float), (kernel > 0).astype(float))
        denominator = s0*s2 - s1*s1
        suitable = (count >= 5) & (denominator > 1e-14)
        y[suitable] = ((q0*s2 - q1*s1) / np.where(suitable, denominator, 1))[suitable]
        return y

    for start in range(0, n, 1024):
        stop = min(n, start + 1024)
        center = np.arange(start, stop)
        idx = center[:, None] + offsets[None, :]
        in_bounds = (idx >= 0) & (idx < n)
        idx = np.clip(idx, 0, n-1)
        d = t[idx] - t[center, None]
        z = np.clip(np.abs(d) / half, 0, 1)
        w = (1-z**3)**3 * in_bounds * weighted[idx]
        w[z >= 1] = 0.
        sv = np.sum(w, axis=1)
        s1 = np.sum(w*d, axis=1)
        s2 = np.sum(w*d*d, axis=1)
        q0 = np.sum(w*xv[idx], axis=1)
        q1 = np.sum(w*xv[idx]*d, axis=1)
        count = np.sum((w > 0), axis=1)
        den = sv*s2 - s1*s1
        goodfit = (count >= 5) & (den > 1e-14)
        y[center[goodfit]] = ((q0*s2 - q1*s1) /
                               np.where(goodfit, den, 1))[goodfit]
    return y


def robust_loess_trend(t, x, valid, span_s=0.5):
    """Two-pass LOWESS, with tricube distances and bisquare robust weights."""
    t = np.asarray(t, dtype=float)
    x = np.asarray(x, dtype=float)
    valid = np.asarray(valid, dtype=bool) & np.isfinite(x)
    trend = _loess_pass(t, x, valid, np.ones(len(t)), span_s)
    eligible = valid & np.isfinite(trend)
    if eligible.sum() < 5:
        return trend
    residual = x[eligible] - trend[eligible]
    median = np.median(residual)
    scale = 1.4826 * median_abs_deviation(residual)
    if not np.isfinite(scale) or scale <= 1e-12:
        return trend
    ratio = np.abs((x - trend - median) / (6 * scale))
    robust = np.square(np.maximum(0., 1. - np.square(np.minimum(ratio, 1.))))
    robust[~np.isfinite(robust)] = 0.
    robust[~eligible] = 0.
    return _loess_pass(t, x, valid, robust, span_s)


def _deviation_outliers(t, x, valid, span_s, multiplier, floor_mm):
    trend = robust_loess_trend(t, x, valid, span_s=span_s)
    residual = np.abs(x - trend)
    eligible = valid & np.isfinite(residual)
    result = np.zeros(len(x), dtype=bool)
    if eligible.sum() < 5:
        return result
    sample = residual[eligible]
    threshold = max(floor_mm, np.median(sample) +
                    multiplier * median_abs_deviation(sample))
    result[eligible] = residual[eligible] > threshold
    return result


def loess_mask(t, x, baseline_invalid, config):
    """Robust local-trend deviation baseline: one eye, masking only."""
    available = ~baseline_invalid
    return _deviation_outliers(t, x, available, config.loess_span_s,
                               config.loess_mad_multiplier, config.loess_floor_mm)


def _pad_large_gaps(t, invalid, min_gap_s, edge_s):
    mask = invalid.copy()
    dt = float(np.median(np.diff(t)))
    transitions = np.flatnonzero(np.diff(np.r_[False, invalid, False]))
    for start, stop in transitions.reshape(-1, 2):
        duration = t[stop-1] - t[start] + dt
        if duration >= min_gap_s:
            lo = np.searchsorted(t, t[start] - edge_s, side="left")
            hi = np.searchsorted(t, t[stop-1] + edge_s, side="right")
            mask[lo:hi] = True
    return mask


def _small_islands(t, invalid, separation_s, width_s):
    """Remove short valid clusters separated from others by long time gaps."""
    out = np.zeros(len(t), dtype=bool)
    indices = np.flatnonzero(~invalid)
    if len(indices) == 0:
        return out
    split = np.flatnonzero(np.diff(t[indices]) > separation_s) + 1
    dt = float(np.median(np.diff(t)))
    for section in np.split(indices, split):
        duration = t[section[-1]] - t[section[0]] + dt
        if duration < width_s:
            out[section] = True
    return out


def kret_rejection_mask(t, x, baseline_invalid, config):
    """Kret--Sjak-Shie-inspired filtering; NOT their full output pipeline.

    Steps: speed-MAD rejection, padding edges of long gaps, two-pass
    trend-deviation rejection with reconsideration, and island rejection.
    Returns newly flagged observations relative to baseline_invalid.
    """
    invalid = baseline_invalid.copy()
    invalid |= dilation_speed_outliers(t, x, invalid, config.rejection_speed_mads)
    invalid = _pad_large_gaps(t, invalid, config.kret_gap_min_s,
                              config.kret_edge_pad_s)
    candidate = ~invalid
    first = _deviation_outliers(t, x, candidate, config.loess_span_s,
                                config.kret_trend_mads, config.kret_trend_floor_mm)
    # Refit without first-pass outliers, then reconsider all candidates.
    second = _deviation_outliers(t, x, candidate & ~first,
                                 config.loess_span_s, config.kret_trend_mads,
                                 config.kret_trend_floor_mm)
    trend = robust_loess_trend(t, x, candidate & ~first, config.loess_span_s)
    residual = np.abs(x - trend)
    fit = candidate & np.isfinite(residual)
    if fit.sum() >= 5:
        trusted = (candidate & ~first) & np.isfinite(residual)
        sample = residual[trusted]
        if sample.size >= 5:
            threshold = max(config.kret_trend_floor_mm,
                            np.median(sample) +
                            config.kret_trend_mads * median_abs_deviation(sample))
            second = fit & (residual > threshold)
    invalid |= second
    invalid |= _small_islands(t, invalid, config.kret_island_gap_s,
                              config.kret_min_island_s)
    return invalid & ~baseline_invalid


def binocular_disagreement_masks(t, left, right, invalid_left, invalid_right, config):
    """Direct local-median disparity baseline with the *same* eye-selection
    heuristic as the innovation method. No second derivative in the score.
    """
    n = len(t)
    false = np.zeros(n, dtype=bool)
    if n < config.binocular_min_calibration_triples + 2:
        return false.copy(), false.copy()
    valid = ~invalid_left & ~invalid_right & np.isfinite(left) & np.isfinite(right)
    if valid.sum() < config.binocular_min_calibration_triples:
        return false.copy(), false.copy()
    disparity = np.where(valid, left - right, np.nan)
    index = pd.to_timedelta(t-t[0], unit="s")
    median_trace = (pd.Series(disparity, index=index)
                    .rolling(pd.Timedelta(seconds=config.disagreement_window_s),
                             center=True, min_periods=5).median().to_numpy())
    residual = disparity - median_trace
    w = (t[1:-1]-t[:-2])/(t[2:]-t[:-2])
    l = np.where(invalid_left, np.nan, left)
    r = np.where(invalid_right, np.nan, right)
    rl = np.full(n, np.nan)
    rr = np.full(n, np.nan)
    rl[1:-1] = l[1:-1] - ((1-w)*l[:-2] + w*l[2:])
    rr[1:-1] = r[1:-1] - ((1-w)*r[:-2] + w*r[2:])
    eligible = np.isfinite(residual) & np.isfinite(rl) & np.isfinite(rr)
    if eligible.sum() < config.binocular_min_calibration_triples:
        return false.copy(), false.copy()
    values = residual[eligible]
    center = np.median(values)
    scale = max(config.binocular_sigma_floor_mm,
                1.4826 * median_abs_deviation(values))
    anomaly = eligible & (np.abs(residual-center) >
                          config.disagreement_sigma_multiplier*scale)
    left_more = np.abs(rl) > np.abs(rr) + config.binocular_min_dominance_mm
    right_more = np.abs(rr) > np.abs(rl) + config.binocular_min_dominance_mm
    return anomaly & left_more, anomaly & right_more
