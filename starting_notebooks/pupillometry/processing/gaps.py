"""Bounded short-gap interpolation with NumPy."""

import numpy as np


def runs(mask):
    edges = np.diff(np.r_[False, np.asarray(mask, dtype=bool), False].astype(int))
    return zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True)


def interpolate_short(t, x, max_gap_s):
    """Fill only bounded gaps whose bracketing observations are close enough."""
    result = x.copy()
    filled = np.zeros(len(x), dtype=bool)
    for start, stop in runs(~np.isfinite(x)):
        if start == 0 or stop == len(x):
            continue
        if t[stop] - t[start - 1] <= max_gap_s + 1e-10:
            result[start:stop] = np.interp(t[start:stop], t[[start - 1, stop]], x[[start - 1, stop]])
            filled[start:stop] = True
    return result, filled
