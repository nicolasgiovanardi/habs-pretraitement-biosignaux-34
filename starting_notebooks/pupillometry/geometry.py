"""Descriptive pupil geometry analysis using the recorded oculometry channels.

Axis deflection is relative to a recording median (not calibrated gaze angle).
Eye-center displacement is relative to a median position (not physical head
motion). Pixel gaze eccentricity is relative to observed median gaze.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .config import EYES, BATCH_PIPELINES


def geometry_features(frame):
    """Geometry proxies on the *existing* sample grid, without imputation."""
    t = frame["time_s"].to_numpy(dtype=float)
    if len(t) < 2 or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError("Geometry requires strictly increasing finite times")
    n = len(t)
    result = pd.DataFrame(index=frame.index)
    for name in ("gaze_x", "gaze_y"):
        result[name] = (frame[name].to_numpy(dtype=float)
                        if name in frame else np.full(n, np.nan))
    gx, gy = result.gaze_x.to_numpy(), result.gaze_y.to_numpy()
    gaze_valid = np.isfinite(gx) & np.isfinite(gy)
    ecc = np.full(n, np.nan)
    if gaze_valid.sum() >= 5:
        ecc[gaze_valid] = np.hypot(
            gx[gaze_valid] - np.median(gx[gaze_valid]),
            gy[gaze_valid] - np.median(gy[gaze_valid]),
        )
    result["gaze_eccentricity_px"] = ecc

    for eye in EYES:
        axis_names = [f"opticalaxis{j}_{eye}" for j in "xyz"]
        angle = np.full(n, np.nan)
        if all(name in frame for name in axis_names):
            vectors = frame[axis_names].to_numpy(dtype=float)
            norms = np.linalg.norm(vectors, axis=1)
            valid = np.isfinite(norms) & (norms > 0.1)
            if valid.sum() >= 20:
                unit = vectors[valid] / norms[valid, None]
                reference = np.median(unit, axis=0)
                reference_norm = np.linalg.norm(reference)
                if reference_norm > 0.1:
                    cosine = unit @ (reference / reference_norm)
                    angle[valid] = np.rad2deg(np.arccos(np.clip(cosine, -1., 1.)))
        result[f"axis_deflection_{eye}_deg"] = angle

        center_names = [f"eyeballcenter{j}_{eye}" for j in "xyz"]
        shift = np.full(n, np.nan)
        if all(name in frame for name in center_names):
            centers = frame[center_names].to_numpy(dtype=float)
            valid = np.isfinite(centers).all(axis=1)
            if valid.sum() >= 20:
                reference = np.median(centers[valid], axis=0)
                shift[valid] = np.linalg.norm(centers[valid] - reference, axis=1)
        result[f"center_displacement_{eye}_mm"] = shift
    return result


def _rho(x, feature, accepted):
    good = accepted & np.isfinite(x) & np.isfinite(feature)
    n = int(good.sum())
    if n < 40 or np.ptp(x[good]) < 1e-10 or np.ptp(feature[good]) < 1e-10:
        return np.nan, n
    return float(spearmanr(x[good], feature[good]).statistic), n


def geometry_rows(recording, retained_by_method, *, gaze_bins=8, min_bin_n=20):
    """Return feature-association, nine-method rejection, and gaze-map rows.

    Each input mask indicates an originally finite sample still retained;
    raw and all eight filters must use the identical source recording.
    """
    if set(retained_by_method) != set(BATCH_PIPELINES):
        raise ValueError("Expected retention masks for all nine methods")
    frame = recording.samples
    features = geometry_features(frame)
    n = len(frame)
    for method, eye_masks in retained_by_method.items():
        for eye in EYES:
            m = np.asarray(eye_masks[eye], dtype=bool)
            if m.shape != (n,):
                raise ValueError(f"Invalid retention shape for {method}/{eye}")
    common = dict(participant=recording.participant, recording=recording.path.stem,
                  task=recording.task)
    feature_rows, rejection_rows, map_rows = [], [], []
    for eye in EYES:
        x = frame[f"pupildiameter_{eye}"].to_numpy(dtype=float)
        accepted = retained_by_method["mask_only"][eye]
        for name in ("gaze_x", "gaze_y", "gaze_eccentricity_px",
                     f"axis_deflection_{eye}_deg",
                     f"center_displacement_{eye}_mm"):
            z = features[name].to_numpy(dtype=float)
            rho, paired = _rho(x, z, accepted)
            observed = np.isfinite(z)
            feature_rows.append(dict(
                **common, eye=eye, feature=name,
                available_samples=int(observed.sum()),
                baseline_paired_samples=paired,
                spearman_rho=rho,
                feature_median=float(np.median(z[observed])) if observed.any() else np.nan,
                feature_p95=float(np.quantile(z[observed], .95)) if observed.any() else np.nan,
            ))

    ecc = features["gaze_eccentricity_px"].to_numpy(dtype=float)
    valid_ecc = np.isfinite(ecc)
    if valid_ecc.sum() >= 20:
        edges = np.unique(np.quantile(ecc[valid_ecc], [0., .25, .5, .75, 1.]))
        if len(edges) == 5:
            for b in range(len(edges)-1):
                inside = valid_ecc & (ecc >= edges[b]) & (
                    (ecc <= edges[b+1]) if b == len(edges)-2 else (ecc < edges[b+1]))
                for eye in EYES:
                    observed = inside & np.isfinite(
                        frame[f"pupildiameter_{eye}"].to_numpy(dtype=float))
                    denominator = int(observed.sum())
                    for method in BATCH_PIPELINES:
                        retained = int(np.count_nonzero(observed & retained_by_method[method][eye]))
                        rejection_rows.append(dict(
                            **common, eye=eye, method=method, gaze_bin=b,
                            gaze_lower_px=float(edges[b]),
                            gaze_upper_px=float(edges[b+1]),
                            observed_samples=denominator,
                            retained_samples=retained,
                            rejected_samples=denominator-retained,
                            rejected_pct=(100*(denominator-retained)/denominator
                                          if denominator else np.nan),
                        ))

    gx = features.gaze_x.to_numpy(dtype=float)
    gy = features.gaze_y.to_numpy(dtype=float)
    valid_gaze = np.isfinite(gx) & np.isfinite(gy)
    if valid_gaze.sum() >= 40:
        xbounds = np.quantile(gx[valid_gaze], [.01, .99])
        ybounds = np.quantile(gy[valid_gaze], [.01, .99])
        if np.ptp(xbounds) > 1e-6 and np.ptp(ybounds) > 1e-6:
            xx = np.linspace(*xbounds, gaze_bins+1)
            yy = np.linspace(*ybounds, gaze_bins+1)
            ix = np.searchsorted(xx, gx, side="right")-1
            iy = np.searchsorted(yy, gy, side="right")-1
            ix[gx == xx[-1]] = gaze_bins-1
            iy[gy == yy[-1]] = gaze_bins-1
            within = valid_gaze & (ix >= 0) & (ix < gaze_bins) & (iy >= 0) & (iy < gaze_bins)
            for i in range(gaze_bins):
                for j in range(gaze_bins):
                    cell = within & (ix == i) & (iy == j)
                    cell_total = int(cell.sum())
                    if not cell_total:
                        continue
                    for eye in EYES:
                        keep = cell & retained_by_method["mask_only"][eye]
                        x = frame[f"pupildiameter_{eye}"].to_numpy(dtype=float)
                        count = int(keep.sum())
                        map_rows.append(dict(
                            **common, eye=eye, gaze_x_bin=i, gaze_y_bin=j,
                            gaze_x_mid_px=float((xx[i]+xx[i+1])/2),
                            gaze_y_mid_px=float((yy[j]+yy[j+1])/2),
                            samples_with_gaze=cell_total,
                            baseline_retained=count,
                            baseline_retained_pct=100*count/cell_total,
                            median_pupil_mm=(float(np.median(x[keep]))
                                             if count >= min_bin_n else np.nan),
                        ))
    return feature_rows, rejection_rows, map_rows


FEATURE_COLUMNS = [
    "participant", "recording", "task", "eye", "feature", "available_samples",
    "baseline_paired_samples", "spearman_rho", "feature_median", "feature_p95",
]
REJECTION_COLUMNS = [
    "participant", "recording", "task", "eye", "method", "gaze_bin",
    "gaze_lower_px", "gaze_upper_px", "observed_samples",
    "retained_samples", "rejected_samples", "rejected_pct",
]
MAP_COLUMNS = [
    "participant", "recording", "task", "eye", "gaze_x_bin", "gaze_y_bin",
    "gaze_x_mid_px", "gaze_y_mid_px", "samples_with_gaze",
    "baseline_retained", "baseline_retained_pct", "median_pupil_mm",
]

def summarize_geometry(out_dir):
    """Participant-balanced summary across recording-specific eccentricity quartiles.

    These quantiles are *relative within a recording*; the pooled summary
    never conflates their physical pixel boundaries.
    """
    out_dir = Path(out_dir)
    rejection = pd.read_csv(out_dir / "geometry_rejection.csv")
    features = pd.read_csv(out_dir / "geometry_features.csv")

    if rejection.empty:
        comparison = pd.DataFrame(columns=[
            "method", "gaze_bin", "participants", "observed_samples",
            "rejected_pct_pooled", "rejected_pct_participant_mean",
        ])
    else:
        p = (rejection.groupby(["participant", "method", "gaze_bin"], as_index=False)
             [["observed_samples", "rejected_samples"]].sum())
        p["pct"] = np.where(p.observed_samples > 0,
                            100*p.rejected_samples/p.observed_samples, np.nan)
        comparison = (p.groupby(["method", "gaze_bin"], as_index=False)
                      .agg(participants=("pct", "count"),
                           observed_samples=("observed_samples", "sum"),
                           rejected_samples=("rejected_samples", "sum"),
                           rejected_pct_participant_mean=("pct", "mean")))
        comparison["rejected_pct_pooled"] = np.where(
            comparison.observed_samples > 0,
            100*comparison.rejected_samples/comparison.observed_samples, np.nan
        )
        comparison = comparison.drop(columns="rejected_samples")
    comparison.to_csv(out_dir / "geometry_comparison.csv", index=False)

    # Median within participant first, then across participants; no iid p-values.
    valid = features.dropna(subset=["spearman_rho"])
    if valid.empty:
        correlation = pd.DataFrame(columns=[
            "eye", "feature", "participants", "median_participant_rho",
        ])
    else:
        p = (valid.groupby(["participant", "eye", "feature"], as_index=False)
             .spearman_rho.median())
        correlation = (p.groupby(["eye", "feature"], as_index=False)
                       .agg(participants=("spearman_rho", "size"),
                            median_participant_rho=("spearman_rho", "median")))
    correlation.to_csv(out_dir / "geometry_correlations_summary.csv", index=False)

    summary = [
        "# Descriptive pupil geometry analysis", "",
        f"Geometry correlations: {len(valid)} recording-eye-feature observations",
        f"across {features.participant.nunique()} participants.", "",
        "Axis deflection means angle to the within-recording median unit axis,",
        "not physical screen gaze angle. Eye-center displacement is from the",
        "within-recording median center, not calibrated head motion.",
        "Gaze eccentricity means pixel distance from median recorded gaze.",
        "Spearman associations are descriptive; no sample-independent p-values",
        "or causal interpretations are reported.", "",
        "The nine-method analysis bins observations by *within-recording* gaze",
        "eccentricity quartile. Each bin's denominator is all originally finite",
        "pupil observations with valid gaze in that bin. Quartiles are omitted",
        "when repeated boundaries prevent a four-bin split.",
        "See geometry_comparison.csv and geometry_correlations_summary.csv.",
        "The gaze-map median requires at least 20 baseline-retained observations",
        "per spatial bin; the occupancy fraction includes missing pupil samples.",
        "Sample times are estimates based on export metadata.", "",
    ]
    (out_dir / "geometry_analysis.md").write_text("\n".join(summary), encoding="utf-8")
    return comparison
