"""Eye geometry, blocked regression and aggregate exploratory data."""
import json
import numpy as np
import pandas as pd
import argparse
from pathlib import Path
from scipy.stats import binned_statistic_2d, spearmanr
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from src.pupillometry.config import EYES, BATCH_PIPELINES, PupilConfig
from src.pupillometry.loader import (
    discover_recordings,
    load_pupil_recording,
    MissingOculometryError,
)
from src.pupillometry.clear import clean_pupil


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


def evaluate_recording(rec, config):
    features = geometry_features(rec.samples)
    cleaned = {method: clean_pupil(rec.samples, method, config)
               for method in BATCH_PIPELINES}
    baseline = cleaned["mask_only"]
    events = metadata_events(rec)
    outputs = {
        "geometry_correlations": descriptive_rows(rec, features, baseline),
        "blocked_geometry_association": geometry_association_rows(rec, features, baseline),
        "gaze_maps": gaze_binned_rows(rec, features, baseline),
        "events_geometry": event_geometry_rows(rec, features, baseline, events),
        "method_geometry": method_geometry_rows(rec, features, cleaned),
        "method_overview": [],
    }
    for method, frame in cleaned.items():
        for eye in ("left", "right"):
            name = f"pupildiameter_{eye}"
            original = rec.samples[name].to_numpy(dtype=float)
            current = frame[name].to_numpy(dtype=float)
            observed = np.isfinite(original)
            retained = observed & np.isfinite(current)
            n = int(observed.sum())
            kept = int(retained.sum())
            rejected = n - kept
            outputs["method_overview"].append(dict(
                participant=rec.participant, recording=rec.path.stem,
                task=rec.task, method=method, eye=eye,
                input_present_pct=100*observed.mean(),
                retained_observed_pct=100*kept/n if n else float("nan"),
                rejected_observed_pct=100*rejected/n if n else float("nan"),
                total_samples=len(original)))
    return outputs


def run(data_dir, out_dir, *, layer="CURATED", task="artefact",
        participants=None, max_recordings=4, continue_on_error=True,
        config=None):
    data_dir, out_dir = Path(data_dir).resolve(), Path(out_dir).resolve()
    if not data_dir.is_dir():
        raise FileNotFoundError(data_dir)
    if data_dir == out_dir or data_dir in out_dir.parents:
        raise ValueError("Output directory must not be inside the dataset directory")
    if task not in {"artefact", "resting-state", "emotion-video", "all"}:
        raise ValueError("Unsupported task")
    if max_recordings is not None and max_recordings < 1:
        raise ValueError("max_recordings must be positive or None")
    config = config if config is not None else PupilConfig()
    paths = discover_recordings(data_dir, layer)
    if task != "all":
        paths = [p for p in paths if f"_task-{task}_" in p.stem]
    if participants:
        chosen = set(participants)
        paths = [p for p in paths if p.parent.name in chosen]
    if max_recordings is not None:
        paths = paths[:max_recordings]
    if not paths:
        raise FileNotFoundError("No matching recordings found")
    results = {name: [] for name in OUTPUTS}
    processed = []
    out_dir.mkdir(parents=True, exist_ok=True)
    for path in paths:
        try:
            rec = load_pupil_recording(path)
            rowsets = evaluate_recording(rec, config)
            for name, rows in rowsets.items():
                results[name].extend(rows)
            processed.append({
                "recording": path.stem, "participant": rec.participant,
                "task": rec.task, "samples": len(rec.samples),
                "effective_rate_hz": rec.info["effective_rate_hz"],
                "reconstructed_rate_hz": rec.info["reconstructed_rate_hz"],
                "timebase_grid_drift_s": rec.info["timebase_grid_drift_s"],
                "timestamp_source": rec.info["timestamp_source"],
            })
            print(f"Geometry: {path.name} ({len(rec.samples)} eye samples)", flush=True)
        except MissingOculometryError as exc:
            results["errors"].append(dict(
                recording=path.stem, error_type=type(exc).__name__, message=str(exc)))
        except Exception as exc:
            if not continue_on_error:
                raise
            results["errors"].append(dict(
                recording=path.stem, error_type=type(exc).__name__, message=str(exc)))
    for name, columns in OUTPUTS.items():
        pd.DataFrame(results[name], columns=columns).to_csv(
            out_dir / f"{name}.csv", index=False)
    pd.DataFrame(processed).to_csv(out_dir / "recording_timebases.csv", index=False)
    manifest = dict(
        layer=layer, task=task, requested=len(paths), processed=len(processed),
        failed=len(results["errors"]),
        methods=list(BATCH_PIPELINES), config=vars(config),
        interpretation={
            "geometry": "association, not causal pupil-foreshortening correction",
            "optical_axis": "relative to within-recording median, not absolute gaze angle",
            "eyeball_centers": "relative per-eye changes; not interpupillary distance",
            "timestamps": "uniform estimates from BDF export, not hardware sample times",
            "blocked_cv": "quadratic-time baseline vs time plus geometry, 2-s purge",
            "sampling": "up to 12000 eligible rows for CV; full rows for descriptive metrics",
            "method_masks": "rejected originally finite observations; raw is unmasked",
            "review": "instructions and detector agreement are not artifact ground truth",
        })
    (out_dir / "report_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8")
    if not processed:
        raise RuntimeError("No geometry recordings analyzed; see errors.csv")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--layer", default="CURATED", choices=["CURATED", "PREPROCESSED"])
    parser.add_argument("--task", default="artefact",
                        choices=["artefact", "resting-state", "emotion-video", "all"])
    parser.add_argument("--participant", action="append", dest="participants")
    parser.add_argument("--max-recordings", type=int, default=4)
    parser.add_argument("--fail-fast", action="store_true")
    args = parser.parse_args()
    run(args.data_dir, args.out_dir, layer=args.layer, task=args.task,
        participants=args.participants, max_recordings=args.max_recordings,
        continue_on_error=not args.fail_fast)


if __name__ == "__main__":
    main()
