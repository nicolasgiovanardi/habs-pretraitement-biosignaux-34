"""Gaze-position correction applied after CLEAR, and the numbers that judge it.

When the eye turns, the tracker sees the pupil at an angle and reports a
smaller diameter (Hayes & Petrov, 2016). We model that effect per recording
and eye as a U-shape in gaze, fitted on the first half of the recording and
applied to the second half:

    hp(pupil) ~ b1*u + b2*u^2 + b3*v + b4*v^2,

where hp() removes slow drift (5 s running median) and u, v are gaze x/y
centred and scaled on the training half. The correction subtracts the fitted
gaze term only; accepted CLEAR values are otherwise unchanged and rejected
samples stay missing.
"""
import numpy as np
import pandas as pd

RATE_HZ = 50  # analysis rate after decimation
DRIFT_S = 5.0  # high-pass window


def high_pass(x, window):
    s = pd.Series(x)
    slow = s.rolling(window, center=True, min_periods=max(3, window // 4)).median()
    return (s - slow).to_numpy()


def gaze_scaling(gx, gy):
    out = []
    for g in (gx, gy):
        centre = np.nanmedian(g)
        spread = 1.4826 * np.nanmedian(np.abs(g - centre))
        out.append((centre, spread if spread > 0 else 1.0))
    return out


def features(gx, gy, scaling):
    (cx, sx), (cy, sy) = scaling
    u, v = (gx - cx) / sx, (gy - cy) / sy
    return np.column_stack([u, u * u, v, v * v])


def fit(y, X):
    ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
    if ok.sum() < 50:
        return None
    A = np.column_stack([np.ones(ok.sum()), X[ok]])
    beta = np.linalg.lstsq(A, y[ok], rcond=None)[0]
    return beta[1:]


def gaze_r2(y, X):
    """Share of the drift-free pupil variance that gaze still explains."""
    ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
    if ok.sum() < 50:
        return np.nan
    A = np.column_stack([np.ones(ok.sum()), X[ok]])
    resid = y[ok] - A @ np.linalg.lstsq(A, y[ok], rcond=None)[0]
    total = np.sum((y[ok] - y[ok].mean()) ** 2)
    return 1 - np.sum(resid ** 2) / total if total > 0 else np.nan


def roughness(y):
    d = np.abs(np.diff(y))
    d = d[np.isfinite(d)]
    return float(np.median(d)) if d.size else np.nan


def corr(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[ok], b[ok])[0, 1]) if ok.sum() > 50 else np.nan


def evaluate(cleaned, rate_hz):
    """Rows per eye comparing CLEAR with CLEAR + gaze correction on the held-out half.

    `cleaned` is a CLEAR output frame with time_s, gaze_x, gaze_y and both
    pupil diameters (rejected samples are NaN).
    """
    step = max(1, int(round(rate_hz / RATE_HZ)))
    frame = cleaned.iloc[::step].reset_index(drop=True)
    window = int(DRIFT_S * RATE_HZ)
    half = len(frame) // 2
    train, test = frame.iloc[:half], frame.iloc[half:]
    gx, gy = (frame[c].to_numpy(float) for c in ("gaze_x", "gaze_y"))
    scaling = gaze_scaling(gx[:half], gy[:half])
    X = features(gx, gy, scaling)
    rows, hp = [], {}
    for eye in ("left", "right"):
        y = high_pass(frame[f"pupildiameter_{eye}"].to_numpy(float), window)
        beta = fit(y[:half], X[:half])
        if beta is None:
            continue
        removed = X[half:] @ beta
        before, after = y[half:], y[half:] - removed
        hp[eye] = (before, after)
        ok = np.isfinite(before) & np.isfinite(removed)
        rows.append(dict(
            eye=eye,
            gaze_r2_clear=gaze_r2(before, X[half:]),
            gaze_r2_corrected=gaze_r2(after, X[half:]),
            removed_variance_pct=100 * np.var(removed[ok]) / np.var(before[ok]) if ok.sum() > 50 else np.nan,
            roughness_clear=roughness(before),
            roughness_corrected=roughness(after),
            test_samples=int(len(test)), train_samples=int(len(train))))
    if len(hp) == 2:
        lr = dict(lr_r_clear=corr(hp["left"][0], hp["right"][0]),
                  lr_r_corrected=corr(hp["left"][1], hp["right"][1]))
        for row in rows:
            row.update(lr)
    return rows
