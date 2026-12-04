"""Exploratory post-CLEAR gaze association and correction on a temporal split.

Fit an additive quadratic gaze term on the training half only. A linear
five-second rolling-mean high pass is applied to pupil and gaze features
on common finite support, separately within each half. Subtract the
training-centered fitted term from original retained test samples at
the native reconstructed rate. CLEAR itself is never changed.
"""
import numpy as np
import pandas as pd

DRIFT_S = 5.0


def high_pass(values, window):
    """Within-block linear detrending; preserve missing values."""
    frame = pd.DataFrame(values)
    return (frame - frame.rolling(
        window, center=True, min_periods=max(3, window // 4)
    ).mean()).to_numpy()


def gaze_scaling(gx, gy):
    """Robust coordinate scaling from the training half only."""
    out = []
    for g in (gx, gy):
        finite = g[np.isfinite(g)]
        centre = np.median(finite) if finite.size else np.nan
        spread = 1.4826 * np.median(np.abs(finite - centre)) if finite.size else np.nan
        out.append((centre, spread if np.isfinite(spread) and spread > 0 else 1.0))
    return out


def features(gx, gy, scaling):
    (cx, sx), (cy, sy) = scaling
    u, v = (gx - cx) / sx, (gy - cy) / sy
    return np.column_stack([u, u * u, v, v * v])


def detrend(y, X, window):
    """Apply the same linear filter to outcome and covariates on common support."""
    block = np.column_stack([y, X])
    block[~np.isfinite(block).all(axis=1)] = np.nan
    residual = high_pass(block, window)
    return residual[:, 0], residual[:, 1:]


def fit(y, X):
    ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
    if ok.sum() < 50:
        return None
    A = np.column_stack([np.ones(ok.sum()), X[ok]])
    beta, _, rank, _ = np.linalg.lstsq(A, y[ok], rcond=None)
    return beta[1:] if rank == A.shape[1] and np.isfinite(beta).all() else None


def correct_test_half(y, X, half, window):
    """Fit on first half; return original and corrected test values."""
    train_y, train_X = y[:half], X[:half]
    hp_y, hp_X = detrend(train_y, train_X, window)
    beta = fit(hp_y, hp_X)
    if beta is None:
        return None
    train_ok = np.isfinite(hp_y) & np.isfinite(hp_X).all(axis=1)
    reference = train_X[train_ok].mean(axis=0)
    before = y[half:].copy()
    corrected = before.copy()
    gaze_term = (X[half:] - reference) @ beta
    candidate = before - gaze_term
    ok = np.isfinite(before) & np.isfinite(gaze_term) & np.isfinite(candidate)
    corrected[ok] = candidate[ok]
    return before, corrected, ok


def gaze_r2(y, X):
    """Descriptive in-block R-squared, not prediction accuracy or artifact truth."""
    ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
    if ok.sum() < 50:
        return np.nan
    A = np.column_stack([np.ones(ok.sum()), X[ok]])
    resid = y[ok] - A @ np.linalg.lstsq(A, y[ok], rcond=None)[0]
    total = np.sum((y[ok] - y[ok].mean()) ** 2)
    return 1 - np.sum(resid ** 2) / total if total > 0 else np.nan


def variance_reduction(before, after):
    """Actual relative change in variance on identical finite samples."""
    ok = np.isfinite(before) & np.isfinite(after)
    if ok.sum() < 50:
        return np.nan
    initial = np.var(before[ok])
    return 100 * (1 - np.var(after[ok]) / initial) if initial > 0 else np.nan


def roughness(y):
    d = np.abs(np.diff(y))
    d = d[np.isfinite(d)]
    return float(np.median(d)) if d.size else np.nan


def corr(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 50 or np.std(a[ok]) == 0 or np.std(b[ok]) == 0:
        return np.nan
    return float(np.corrcoef(a[ok], b[ok])[0, 1])


def evaluate(cleaned, rate_hz):
    """Compare CLEAR and optional correction on the native-grid second half.

    The temporal split applies to the correction model, conditional on
    CLEAR's precomputed full-recording mask. Test-half R-squared describes
    association; it is not a physiological or predictive accuracy measure.
    """
    if not np.isfinite(rate_hz) or rate_hz <= 0:
        raise ValueError("Need a positive reconstructed sampling rate")
    half = len(cleaned) // 2
    window = max(3, round(DRIFT_S * rate_hz))
    gx, gy = (cleaned[c].to_numpy(float) for c in ("gaze_x", "gaze_y"))
    X = features(gx, gy, gaze_scaling(gx[:half], gy[:half]))
    test_X = X[half:]
    rows, raw = [], {}
    for eye in ("left", "right"):
        y = cleaned[f"pupildiameter_{eye}"].to_numpy(float)
        pair = correct_test_half(y, X, half, window)
        if pair is None:
            continue
        before, after, corrected = pair
        # Missing gaze is never a new rejection. Both measurements are
        # compared on the same finite support, with unchanged values there.
        hp_before, hp_X = detrend(before, test_X, window)
        hp_after, _ = detrend(after, test_X, window)
        raw[eye] = (before, after)
        rows.append(dict(
            eye=eye,
            gaze_r2_clear=gaze_r2(hp_before, hp_X),
            gaze_r2_corrected=gaze_r2(hp_after, hp_X),
            gaze_r2_raw_clear=gaze_r2(before, test_X),
            gaze_r2_raw_corrected=gaze_r2(after, test_X),
            variance_reduction_pct=variance_reduction(before, after),
            roughness_clear=roughness(before),
            roughness_corrected=roughness(after),
            lr_r_clear=np.nan,
            lr_r_corrected=np.nan,
            corrected_samples=int(corrected.sum()),
            test_samples=len(before),
            train_samples=half,
            analysis_rate_hz=float(rate_hz)))
    if len(raw) == 2:
        lr = dict(lr_r_clear=corr(raw["left"][0], raw["right"][0]),
                  lr_r_corrected=corr(raw["left"][1], raw["right"][1]))
        for row in rows:
            row.update(lr)
    return rows
