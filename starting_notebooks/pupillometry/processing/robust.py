"""SciPy-backed pupil speed diagnostics and sample rejection."""

import numpy as np
import pandas as pd
from scipy.stats import median_abs_deviation


def speed(t, x):
    """Only adjacent finite observations count; never bridge missing runs."""
    pairs = np.isfinite(x[:-1]) & np.isfinite(x[1:])
    return np.abs(np.diff(x)[pairs] / np.diff(t)[pairs])


def speed_threshold(values, multiplier):
    """Unscaled MAD rule inspired by Kret & Sjak-Shie (2019), Eq. 3."""
    return (np.median(values) + multiplier * median_abs_deviation(values)
            if len(values) else np.nan)


def peak_speed(t, observed):
    edge_speed = np.abs(np.diff(observed) / np.diff(t))
    return np.fmax(np.r_[np.nan, edge_speed], np.r_[edge_speed, np.nan])


def dilation_speed_outliers(t, pupil, invalid, multiplier):
    """Kret & Sjak-Shie (2019), Eqs. 1–3, on adjacent remaining observations."""
    peak = peak_speed(t, np.where(invalid, np.nan, pupil))
    cutoff = speed_threshold(peak[np.isfinite(peak)], multiplier)
    return peak > cutoff


def signed_innovation(t, observed):
    """Signed time-weighted leave-one-out residual, NaN at endpoints.

    This primitive is shared by curvature and binocular disagreement.
    The same interpolation is used for irregularly spaced observations.
    """
    weight = (t[1:-1] - t[:-2]) / (t[2:] - t[:-2])
    predicted = observed[:-2] + weight * (observed[2:] - observed[:-2])
    return np.r_[np.nan, observed[1:-1] - predicted, np.nan]


def curvature_error(t, observed):
    """Absolute time-weighted leave-one-out residual (mm) on finite triples."""
    return np.abs(signed_innovation(t, observed))


def local_linear_loo_score(t, x, valid, window_points):
    """Predict each center from a least-squares line fitted to neighbors only."""
    if window_points not in (3, 5, 7, 9):
        raise ValueError("window_points must be one of 3, 5, 7, 9")
    t, x = np.asarray(t, float), np.asarray(x, float)
    valid = np.asarray(valid, bool) & np.isfinite(x)
    n = len(x)
    half = window_points//2
    score = np.full(n, np.nan)
    centers = np.arange(half, n-half)
    count = window_points-1
    sum_u = np.zeros(len(centers))
    sum_y = np.zeros(len(centers))
    sum_uu = np.zeros(len(centers))
    sum_uy = np.zeros(len(centers))
    eligible = valid[centers].copy()
    for offset in range(-half, half+1):
        if offset == 0:
            continue
        neighbor = centers+offset
        eligible &= valid[neighbor]
        u = t[neighbor]-t[centers]
        y = x[neighbor]
        sum_u += u
        sum_y += y
        sum_uu += u*u
        sum_uy += u*y
    denominator = count*sum_uu-sum_u*sum_u
    eligible &= denominator > np.finfo(float).eps
    if eligible.any():
        slope = (count*sum_uy[eligible]-sum_u[eligible]*sum_y[eligible])/denominator[eligible]
        intercept = (sum_y[eligible]-slope*sum_u[eligible])/count
        score[centers[eligible]] = np.abs(x[centers[eligible]]-intercept)
    return score


def five_point_curvature_error(t, observed):
    """Four-neighbor local linear prediction; all five samples must be finite."""
    return local_linear_loo_score(t, observed, np.isfinite(observed), 5)


def moving_average_error(t, observed):
    """Ong et al. (2025), Eqs. 4–5, on the uniformly sampled export grid."""
    # Match the duration of 23 samples at 120 Hz on this recording's grid.
    window = max(1, round((23 / 120) / np.median(np.diff(t))))
    trend = pd.Series(observed).rolling(window, min_periods=window).mean()
    return np.abs(observed - trend.to_numpy())


def adaptive_curvature_threshold(score, method, config):
    """Recording-eye calibration, unscaled MAD; no Gaussian model.

    Returns (cutoff_mm, status). Insufficient or numerically degenerate
    calibration uses the existing fixed threshold, not a fabricated scale.
    """
    if method not in ("mask_curvature_mad", "mask_curvature_quantile",
                      "mask_curvature5_mad", "mask_curvature5_quantile"):
        raise ValueError(f"Unknown adaptive curvature method: {method}")
    multiplier = (config.curvature5_mad_multiplier if method == "mask_curvature5_mad"
                  else config.curvature_mad_multiplier)
    if method == "mask_curvature5_mad" and multiplier is None:
        raise ValueError("Five-point MAD requires an explicitly calibrated multiplier")
    values = np.asarray(score, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < config.curvature_min_scores:
        return config.curvature_cutoff_mm, "insufficient_scores"
    if method.endswith("_quantile"):
        cutoff = float(np.quantile(values, config.curvature_quantile))
    else:
        center = float(np.median(values))
        mad = float(np.median(np.abs(values-center)))
        if mad <= 1e-12:
            return config.curvature_cutoff_mm, "degenerate_mad"
        cutoff = center + multiplier*mad
    if not np.isfinite(cutoff) or cutoff <= 1e-12:
        return config.curvature_cutoff_mm, "degenerate_cutoff"
    return cutoff, "adaptive"
