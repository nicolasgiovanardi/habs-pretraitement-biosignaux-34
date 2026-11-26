"""Binocular-disagreement rejection with local residual attribution."""
import numpy as np
import pandas as pd
from scipy.stats import median_abs_deviation
from src.pupillometry.curvature import signed_innovation


def binocular_disagreement_scores(t, left, right, invalid_left, invalid_right, config):
    """Direct local-median disparity baseline with eye attribution based on the larger
    absolute local residual.
    """
    n = len(t)
    missing = np.full(n, np.nan)
    if n < config.binocular_min_calibration_triples + 2:
        return (missing.copy(), missing.copy()), np.nan
    valid = ~invalid_left & ~invalid_right & np.isfinite(left) & np.isfinite(right)
    if valid.sum() < config.binocular_min_calibration_triples:
        return (missing.copy(), missing.copy()), np.nan
    disparity = np.where(valid, left - right, np.nan)
    index = pd.to_timedelta(t-t[0], unit="s")
    median_trace = (pd.Series(disparity, index=index)
                    .rolling(pd.Timedelta(seconds=config.disagreement_window_s),
                             center=True, min_periods=5).median().to_numpy())
    residual = disparity - median_trace
    rl = signed_innovation(t, np.where(invalid_left, np.nan, left))
    rr = signed_innovation(t, np.where(invalid_right, np.nan, right))
    eligible = np.isfinite(residual) & np.isfinite(rl) & np.isfinite(rr)
    if eligible.sum() < config.binocular_min_calibration_triples:
        return (missing.copy(), missing.copy()), np.nan
    values = residual[eligible]
    center = np.median(values)
    scale = max(config.binocular_sigma_floor_mm,
                1.4826 * median_abs_deviation(values))
    left_more = np.abs(rl) > np.abs(rr) + config.binocular_min_dominance_mm
    right_more = np.abs(rr) > np.abs(rl) + config.binocular_min_dominance_mm
    score = np.abs(residual-center)
    return (np.where(eligible&left_more,score,np.nan),
            np.where(eligible&right_more,score,np.nan)), scale


def binocular_disagreement_masks(t,left,right,invalid_left,invalid_right,config):
    scores, scale = binocular_disagreement_scores(t,left,right,invalid_left,invalid_right,config)
    return tuple(score>config.disagreement_sigma_multiplier*scale for score in scores)
