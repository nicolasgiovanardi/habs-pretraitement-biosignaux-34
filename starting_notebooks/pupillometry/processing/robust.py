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
    if method not in ("mask_curvature_mad", "mask_curvature_quantile"):
        raise ValueError(f"Unknown adaptive curvature method: {method}")
    values = np.asarray(score, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < config.curvature_min_scores:
        return config.curvature_cutoff_mm, "insufficient_scores"
    if method == "mask_curvature_quantile":
        cutoff = float(np.quantile(values, config.curvature_quantile))
    else:
        center = float(np.median(values))
        mad = float(np.median(np.abs(values-center)))
        if mad <= 1e-12:
            return config.curvature_cutoff_mm, "degenerate_mad"
        cutoff = center + config.curvature_mad_multiplier*mad
    if not np.isfinite(cutoff) or cutoff <= 1e-12:
        return config.curvature_cutoff_mm, "degenerate_cutoff"
    return cutoff, "adaptive"
