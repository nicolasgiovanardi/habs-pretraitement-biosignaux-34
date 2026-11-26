"""Gaze-bin, event and method-specific geometry summaries."""
import json
import numpy as np
from scipy.stats import binned_statistic_2d
from src.pupillometry.config import EYES


def gaze_binned_rows(rec, features, clean, bins=16, min_count=30):
    """Per-eye gaze-bin occupancy, robust pupil median and missingness."""
    gx, gy = features.gaze_x.to_numpy(), features.gaze_y.to_numpy()
    valid_gaze = np.isfinite(gx) & np.isfinite(gy)
    if valid_gaze.sum() < 100:
        return []
    xlim = np.quantile(gx[valid_gaze], [0.01, 0.99])
    ylim = np.quantile(gy[valid_gaze], [0.01, 0.99])
    if np.ptp(xlim) < 1e-6 or np.ptp(ylim) < 1e-6:
        return []
    edges = (np.linspace(*xlim, bins+1), np.linspace(*ylim, bins+1))
    counts, _, _ = np.histogram2d(gx[valid_gaze], gy[valid_gaze], bins=edges)
    rows = []
    for eye in EYES:
        x = rec.samples[f"pupildiameter_{eye}"].to_numpy(dtype=float)
        accepted = valid_gaze & ~clean[f"{eye}_flagged"].to_numpy(dtype=bool)
        finite = accepted & np.isfinite(x)
        # Median is calculated only on retained samples; coverage always uses
        # every sample with finite gaze, avoiding conditional-rate distortion.
        if finite.any():
            median, _, _, _ = binned_statistic_2d(
                gx[finite], gy[finite], x[finite], statistic="median", bins=edges)
        else:
            median = np.full((bins, bins), np.nan)
        kept, _, _ = np.histogram2d(gx[finite], gy[finite], bins=edges)
        center = np.nanmedian(x[finite]) if finite.any() else np.nan
        for i in range(bins):
            for j in range(bins):
                n = int(counts[i, j])
                if n == 0:
                    continue
                rows.append(dict(
                    participant=rec.participant, recording=rec.path.stem,
                    task=rec.task, eye=eye,
                    bin_x=i, bin_y=j, gaze_x_mid_px=float((edges[0][i]+edges[0][i+1])/2),
                    gaze_y_mid_px=float((edges[1][j]+edges[1][j+1])/2),
                    total_with_gaze=n, retained_with_gaze=int(kept[i, j]),
                    retained_fraction=float(kept[i, j]/n),
                    median_pupil_mm=float(median[i, j]) if n >= min_count and kept[i,j] >= min_count else np.nan,
                    median_shift_mm=float(median[i,j]-center) if n >= min_count and kept[i,j] >= min_count else np.nan,
                ))
    return rows


def metadata_events(rec):
    """Align full-session metadata events to the exported task segment."""
    path = rec.path.parent / f"{rec.participant}_day-{rec.day}_metadata.json"
    if not path.is_file():
        return []
    metadata = json.loads(path.read_text(encoding="utf-8"))
    segment = metadata.get("dataset_export", {}).get("segments", {}).get(rec.task, {})
    origin = segment.get("metadata_time_origin_s")
    if origin is None or not np.isfinite(float(origin)):
        return []
    t0, t1 = float(rec.samples.time_s.iloc[0]), float(rec.samples.time_s.iloc[-1])
    events = []
    for e in metadata.get("events", []):
        onset = e.get("onset_s")
        if onset is None or not np.isfinite(float(onset)):
            continue
        duration = float(e.get("duration_s") or 0.)
        relative = float(onset) - float(origin)
        if relative + max(0., duration) < t0 or relative > t1:
            continue
        events.append(dict(onset_s=relative, duration_s=max(0., duration),
                           marker=e.get("marker_id"), label=e.get("instruction_text") or e.get("trial_type") or "",
                           trial_type=e.get("trial_type", "")))
    return sorted(events, key=lambda e: e["onset_s"])


def event_geometry_rows(rec, features, clean, events):
    """Record window summaries; metadata instruction does not label artifact truth."""
    t = rec.samples.time_s.to_numpy(dtype=float)
    gx = features.gaze_x.to_numpy(dtype=float)
    gy = features.gaze_y.to_numpy(dtype=float)
    left = rec.samples.pupildiameter_left.to_numpy(dtype=float)
    right = rec.samples.pupildiameter_right.to_numpy(dtype=float)
    rows = []
    for e in events:
        start = float(e["onset_s"])
        stop = min(float(t[-1]), start + max(0.5, float(e["duration_s"])))
        inside = (t >= start) & (t <= stop)
        if not inside.any():
            continue
        row = dict(participant=rec.participant, recording=rec.path.stem, task=rec.task,
                   marker=e["marker"], trial_type=e["trial_type"], instruction=e["label"],
                   segment_onset_s=start, event_duration_s=e["duration_s"],
                   samples=int(inside.sum()),
                   median_gaze_x_px=float(np.nanmedian(gx[inside])) if np.isfinite(gx[inside]).any() else np.nan,
                   median_gaze_y_px=float(np.nanmedian(gy[inside])) if np.isfinite(gy[inside]).any() else np.nan)
        pair = inside & np.isfinite(left) & np.isfinite(right)
        row["median_abs_interocular_difference_mm"] = (
            float(np.median(np.abs(left[pair]-right[pair]))) if pair.any() else np.nan)
        for eye in EYES:
            y = rec.samples[f"pupildiameter_{eye}"].to_numpy(dtype=float)
            invalid = clean[f"{eye}_flagged"].to_numpy(dtype=bool)
            row[f"{eye}_rejected_pct"] = float(100*invalid[inside].mean())
            v = inside & ~invalid & np.isfinite(y)
            row[f"{eye}_median_retained_diameter_mm"] = (
                float(np.median(y[v])) if v.any() else np.nan)
            axis = features[f"axis_deflection_{eye}_deg"].to_numpy(dtype=float)
            row[f"{eye}_median_axis_deflection_deg"] = (
                float(np.median(axis[inside & np.isfinite(axis)]))
                if (inside & np.isfinite(axis)).any() else np.nan)
        rows.append(row)
    return rows


def method_geometry_rows(rec, features, cleaned, bins=8):
    """Rejection rate conditional on gaze eccentricity, relative to observed data.

    "raw" retains all observed samples even though it reports diagnostic masks.
    """
    ecc = features.gaze_eccentricity_px.to_numpy(dtype=float)
    finite = np.isfinite(ecc)
    if finite.sum() < 100:
        return []
    edges = np.unique(np.quantile(ecc[finite], np.linspace(0, 1, bins+1)))
    if len(edges) < 3:
        return []
    rows = []
    for eye in EYES:
        original = rec.samples[f"pupildiameter_{eye}"].to_numpy(dtype=float)
        observed = np.isfinite(original) & finite
        for method, cleaned_frame in cleaned.items():
            output = cleaned_frame[f"pupildiameter_{eye}"].to_numpy(dtype=float)
            rejected = np.isfinite(original) & ~np.isfinite(output)
            for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
                members = observed & (ecc >= lo) & (
                    (ecc <= hi) if i == len(edges)-2 else (ecc < hi))
                count = int(members.sum())
                if not count:
                    continue
                rows.append(dict(participant=rec.participant, recording=rec.path.stem,
                                 task=rec.task, method=method, eye=eye,
                                 eccentricity_bin=i, median_eccentricity_px=float(np.median(ecc[members])),
                                 observed_samples=count, rejected_observed=int(rejected[members].sum()),
                                 rejected_observed_pct=float(100*rejected[members].mean())))
    return rows


OUTPUTS = {
    "geometry_correlations": ["participant", "recording", "task", "eye", "variable",
                              "spearman_rho", "paired_samples", "total_samples",
                              "retained_pct", "effective_rate_hz",
                              "reconstructed_rate_hz", "rate_discrepancy_pct"],
    "blocked_geometry_association": ["participant", "recording", "task", "eye",
                                     "paired_samples", "evaluated_samples",
                                     "baseline_rmse_mm", "geometry_rmse_mm",
                                     "mse_reduction_pct"],
    "gaze_maps": ["participant", "recording", "task", "eye", "bin_x", "bin_y",
                  "gaze_x_mid_px", "gaze_y_mid_px", "total_with_gaze",
                  "retained_with_gaze", "retained_fraction",
                  "median_pupil_mm", "median_shift_mm"],
    "events_geometry": ["participant", "recording", "task", "marker",
                        "trial_type", "instruction", "segment_onset_s",
                        "event_duration_s", "samples",
                        "median_gaze_x_px", "median_gaze_y_px",
                        "median_abs_interocular_difference_mm",
                        "left_rejected_pct", "left_median_retained_diameter_mm",
                        "left_median_axis_deflection_deg",
                        "right_rejected_pct", "right_median_retained_diameter_mm",
                        "right_median_axis_deflection_deg"],
    "method_geometry": ["participant", "recording", "task", "method", "eye",
                        "eccentricity_bin", "median_eccentricity_px",
                        "observed_samples", "rejected_observed",
                        "rejected_observed_pct"],
    "method_overview": ["participant", "recording", "task", "method", "eye",
                        "input_present_pct", "retained_observed_pct",
                        "rejected_observed_pct", "total_samples"],
    "errors": ["recording", "error_type", "message"],
}
