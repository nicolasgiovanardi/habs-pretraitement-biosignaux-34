"""Relative eye geometry features and blocked predictive association."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from src.pupillometry.config import EYES


def _unit_axis(frame, eye):
    """Angle to the recording's median unit optical-axis vector, NOT gaze angle."""
    names = [f"opticalaxis{axis}_{eye}" for axis in "xyz"]
    if not set(names).issubset(frame.columns):
        return np.full(len(frame), np.nan)
    xyz = frame[names].to_numpy(dtype=float)
    norms = np.linalg.norm(xyz, axis=1)
    valid = np.isfinite(norms) & (norms > 0.1)
    unit = np.full_like(xyz, np.nan)
    unit[valid] = xyz[valid] / norms[valid, None]
    if valid.sum() < 20:
        return np.full(len(frame), np.nan)
    ref = np.nanmedian(unit, axis=0)
    norm = np.linalg.norm(ref)
    if not np.isfinite(norm) or norm < 0.1:
        return np.full(len(frame), np.nan)
    dots = np.einsum("ij,j->i", unit, ref/norm)
    return np.rad2deg(np.arccos(np.clip(dots, -1, 1)))


def _center_displacement(frame, eye):
    """Distance from per-eye median center; never interpret as physical IPD."""
    names = [f"eyeballcenter{axis}_{eye}" for axis in "xyz"]
    if not set(names).issubset(frame.columns):
        return np.full(len(frame), np.nan)
    xyz = frame[names].to_numpy(dtype=float)
    valid = np.isfinite(xyz).all(axis=1)
    result = np.full(len(frame), np.nan)
    if valid.sum() < 20:
        return result
    ref = np.median(xyz[valid], axis=0)
    result[valid] = np.linalg.norm(xyz[valid] - ref, axis=1)
    return result


def geometry_features(frame):
    """Return physically labeled features without modifying observed signals."""
    if "time_s" not in frame or frame.time_s.isna().any():
        raise ValueError("A finite common time_s axis is required")
    t = frame.time_s.to_numpy(dtype=float)
    if not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError("Time must be finite and strictly increasing")
    features = pd.DataFrame(index=frame.index)
    for name in ("gaze_x", "gaze_y"):
        features[name] = (frame[name].to_numpy(dtype=float)
                          if name in frame else np.full(len(frame), np.nan))
    for eye in EYES:
        features[f"axis_deflection_{eye}_deg"] = _unit_axis(frame, eye)
        features[f"center_displacement_{eye}_mm"] = _center_displacement(frame, eye)
    gx = features.gaze_x.to_numpy(dtype=float)
    gy = features.gaze_y.to_numpy(dtype=float)
    finite = np.isfinite(gx) & np.isfinite(gy)
    ecc = np.full(len(frame), np.nan)
    if finite.sum() >= 5:
        cx, cy = np.median(gx[finite]), np.median(gy[finite])
        ecc[finite] = np.hypot(gx[finite]-cx, gy[finite]-cy)
    features["gaze_eccentricity_px"] = ecc
    return features


def _correlation(x, y, mask):
    valid = mask & np.isfinite(x) & np.isfinite(y)
    if valid.sum() < 40 or np.ptp(x[valid]) < 1e-8 or np.ptp(y[valid]) < 1e-8:
        return np.nan, int(valid.sum())
    # Spearman rho is descriptive; temporally autocorrelated samples do not
    # provide independent-observation significance.
    return float(spearmanr(x[valid], y[valid]).statistic), int(valid.sum())


def descriptive_rows(rec, features, clean):
    rows = []
    time = rec.samples.time_s.to_numpy(dtype=float)
    for eye in EYES:
        observed = rec.samples[f"pupildiameter_{eye}"].to_numpy(dtype=float)
        acceptable = ~clean[f"{eye}_flagged"].to_numpy(dtype=bool)
        rho_cols = ["gaze_x", "gaze_y", "gaze_eccentricity_px",
                    f"axis_deflection_{eye}_deg", f"center_displacement_{eye}_mm"]
        for col in rho_cols:
            rho, n = _correlation(observed, features[col].to_numpy(dtype=float), acceptable)
            rows.append(dict(
                participant=rec.participant, recording=rec.path.stem, task=rec.task,
                eye=eye, variable=col, spearman_rho=rho, paired_samples=n,
                total_samples=len(time), retained_pct=100*acceptable.mean(),
                effective_rate_hz=rec.info["effective_rate_hz"],
                reconstructed_rate_hz=rec.info["reconstructed_rate_hz"],
                rate_discrepancy_pct=rec.info["rate_discrepancy_percent"],
            ))
    return rows


def _regression_matrix(t, features, eye):
    span = max(float(np.ptp(t)), 1e-8)
    time = 2*(t-t[0])/span - 1
    baseline = np.column_stack([time, time*time])
    gx = features.gaze_x.to_numpy(dtype=float)
    gy = features.gaze_y.to_numpy(dtype=float)
    # No whole-recording feature standardization: scaling is fit within each fold.
    extra = np.column_stack([
        gx, gy, gx*gx, gy*gy, gx*gy,
        features[f"axis_deflection_{eye}_deg"].to_numpy(dtype=float),
        features[f"center_displacement_{eye}_mm"].to_numpy(dtype=float),
    ])
    return baseline, np.column_stack([baseline, extra])


def blocked_geometry_association(t, target, features, eye, accepted,
                                 n_folds=5, max_rows=12000, purge_s=2.0):
    """Blocked out-of-sample error reduction over a quadratic time baseline.

    Folds are non-overlapping, contiguous in time; train observations within
    purge_s of each test interval are removed. Both models see the same
    eligible observations. Negative improvements are permitted.
    These associations are NOT causal or a prediction of real artifact labels.
    """
    t = np.asarray(t, dtype=float)
    y = np.asarray(target, dtype=float)
    baseline, extended = _regression_matrix(t, features, eye)
    usable = (np.asarray(accepted, dtype=bool) & np.isfinite(y)
              & np.isfinite(extended).all(axis=1))
    ids = np.flatnonzero(usable)
    if ids.size < max(200, n_folds*30):
        return dict(paired_samples=int(ids.size), evaluated_samples=0,
                    baseline_rmse_mm=np.nan, geometry_rmse_mm=np.nan,
                    mse_reduction_pct=np.nan)
    if ids.size > max_rows:
        ids = ids[np.unique(np.linspace(0, ids.size-1, max_rows).astype(int))]
    tx, yy, b, z = t[ids], y[ids], baseline[ids], extended[ids]
    intervals = np.linspace(t[0], t[-1], n_folds + 1)
    baseline_sse = 0.0
    geometric_sse = 0.0
    evaluated = 0
    for f in range(n_folds):
        test = ((tx >= intervals[f]) &
                ((tx <= intervals[f+1]) if f == n_folds-1
                 else (tx < intervals[f+1])))
        if test.sum() < 20:
            continue
        lo, hi = np.min(tx[test]), np.max(tx[test])
        train = ~test & ((tx < lo-purge_s) | (tx > hi+purge_s))
        if train.sum() < 100:
            continue
        for X, label in ((b, "baseline"), (z, "geometry")):
            estimator = make_pipeline(StandardScaler(), Ridge(alpha=20.))
            estimator.fit(X[train], yy[train])
            sq = float(np.square(yy[test] - estimator.predict(X[test])).sum())
            if label == "baseline":
                baseline_sse += sq
            else:
                geometric_sse += sq
        evaluated += int(test.sum())
    if evaluated == 0 or baseline_sse <= 1e-12:
        return dict(paired_samples=int(usable.sum()), evaluated_samples=evaluated,
                    baseline_rmse_mm=np.nan, geometry_rmse_mm=np.nan,
                    mse_reduction_pct=np.nan)
    return dict(
        paired_samples=int(usable.sum()), evaluated_samples=evaluated,
        baseline_rmse_mm=float(np.sqrt(baseline_sse/evaluated)),
        geometry_rmse_mm=float(np.sqrt(geometric_sse/evaluated)),
        mse_reduction_pct=float(100*(baseline_sse-geometric_sse)/baseline_sse))


def geometry_association_rows(rec, features, clean):
    t = rec.samples.time_s.to_numpy(dtype=float)
    rows = []
    for eye in EYES:
        y = rec.samples[f"pupildiameter_{eye}"].to_numpy(dtype=float)
        accepted = ~clean[f"{eye}_flagged"].to_numpy(dtype=bool)
        rows.append(dict(participant=rec.participant, recording=rec.path.stem,
                         task=rec.task, eye=eye,
                         **blocked_geometry_association(t, y, features, eye, accepted)))
    return rows
