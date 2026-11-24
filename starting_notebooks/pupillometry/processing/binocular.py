"""Binocular differential innovations for conservative eye-specific spike masking.

This is not a claim of novel second-derivative detection. The exact invariant is
the cancellation of an arbitrary *shared* signal; deployment requires testing
the assumption that the two eyes have near-equal common-mode dynamics.
"""
import numpy as np
from .robust import signed_innovation


def innovation_scores(t, left, right, invalid_left, invalid_right, config):
    """Return per-eye threshold-normalized scores on attributable samples.

    Let R_e be the sample minus its timestamp-weighted interpolation between
    adjacent samples for eye e. With w=(t_i-t_(i-1))/(t_(i+1)-t_(i-1)), define
    c_i=sqrt(1+(1-w)^2+w^2) and D_i=(R_L-R_R)/c_i.
    Under x_e=s(t)+a_e+b_e*t+noise_e, D_i removes s, a_e and b_e exactly.
    An isolated one-eye spike has twice its neighboring differential innovation
    on a uniform sampling grid (in the noiseless case).

    The MAD scale is learned unsupervised on the *same* recording. It does not
    confer a formal finite-sample false-alarm guarantee, especially with
    correlated noise, gaze-dependent interocular differences, or sparse data.
    """
    t = np.asarray(t, dtype=float)
    left = np.asarray(left, dtype=float)
    right = np.asarray(right, dtype=float)
    invalid_left = np.asarray(invalid_left, dtype=bool)
    invalid_right = np.asarray(invalid_right, dtype=bool)
    n = len(t)
    if any(a.shape != (n,) for a in (left, right, invalid_left, invalid_right)):
        raise ValueError("Binocular arrays must match the one-dimensional time axis")
    if not np.isfinite(t).all() or (n > 1 and np.any(np.diff(t) <= 0)):
        raise ValueError("Binocular timestamps must be finite and strictly increasing")
    undefined = np.full(n, np.nan)
    if n < max(5, config.binocular_min_calibration_triples + 2):
        return undefined.copy(), undefined.copy()

    x_left = np.where(invalid_left, np.nan, left)
    x_right = np.where(invalid_right, np.nan, right)
    # Signed innovations are necessary for exact common-mode cancellation.
    w = (t[1:-1] - t[:-2]) / (t[2:] - t[:-2])
    c = np.sqrt(1.0 + (1.0-w)**2 + w**2)
    innovation_left = signed_innovation(t, x_left)
    innovation_right = signed_innovation(t, x_right)
    differential = np.full(n, np.nan)
    differential[1:-1] = (innovation_left[1:-1] -
                           innovation_right[1:-1]) / c
    eligible = np.isfinite(differential)
    if np.count_nonzero(eligible) < config.binocular_min_calibration_triples:
        return undefined.copy(), undefined.copy()

    values = differential[eligible]
    median = np.median(values)
    sigma = max(config.binocular_sigma_floor_mm,
                1.4826 * np.median(np.abs(values - median)))
    if not config.binocular_adaptive_scale:
        sigma = config.binocular_sigma_floor_mm
    score = np.abs(differential - median)
    prev = np.r_[np.nan, score[:-1]]
    next_ = np.r_[score[1:], np.nan]
    local_max = (score > config.binocular_peak_ratio * np.maximum(prev, next_))
    candidate = eligible & local_max if config.binocular_local_peak else eligible
    margin = config.binocular_min_dominance_mm if config.binocular_dominance else 0.0
    dom_left = np.abs(innovation_left) > (
        np.abs(innovation_right) + margin)
    dom_right = np.abs(innovation_right) > (
        np.abs(innovation_left) + margin)
    # Residual dominance is a heuristic eye attribution, not an identifiable
    # direction of corruption without an additional smoothness/noise bound.
    # Do not touch original baseline-invalid samples.
    return (np.where(candidate & dom_left, score / sigma, np.nan),
            np.where(candidate & dom_right, score / sigma, np.nan))


def differential_innovation_masks(t, left, right, invalid_left, invalid_right, config):
    scores = innovation_scores(t, left, right, invalid_left, invalid_right, config)
    return tuple(score > config.binocular_sigma_multiplier for score in scores)
