"""SciPy-backed pupil speed diagnostics and sample rejection."""

import numpy as np
from scipy.stats import median_abs_deviation


def speed(t, x):
    """Only adjacent finite observations count; never bridge missing runs."""
    pairs = np.isfinite(x[:-1]) & np.isfinite(x[1:])
    return np.abs(np.diff(x)[pairs] / np.diff(t)[pairs])


def speed_threshold(values, multiplier):
    """Unscaled MAD rule inspired by Kret & Sjak-Shie (2019), Eq. 3."""
    return (np.median(values) + multiplier * median_abs_deviation(values)
            if len(values) else np.nan)


def dilation_speed_outliers(t, pupil, invalid, multiplier):
    """Kret & Sjak-Shie (2019), Eqs. 1–3, on adjacent remaining observations."""
    observed = np.where(invalid, np.nan, pupil)
    edge_speed = np.abs(np.diff(observed) / np.diff(t))
    peak = np.fmax(np.r_[np.nan, edge_speed], np.r_[edge_speed, np.nan])
    cutoff = speed_threshold(peak[np.isfinite(peak)], multiplier)
    return peak > cutoff


def curvature_outliers(t, pupil, invalid, cutoff_mm):
    """Flag the centre of each valid triple by leave-one-out linear prediction error."""
    observed = np.where(invalid, np.nan, pupil)
    weight = (t[1:-1] - t[:-2]) / (t[2:] - t[:-2])
    predicted = observed[:-2] + weight * (observed[2:] - observed[:-2])
    return np.r_[False, np.abs(observed[1:-1] - predicted) > cutoff_mm, False]
