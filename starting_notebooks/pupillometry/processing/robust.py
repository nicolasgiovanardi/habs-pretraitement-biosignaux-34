"""SciPy-backed speed diagnostics; thresholds do not change preprocessing."""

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
