"""Research-oriented visualization of oculometry and masking geometry.

All plots are diagnostic; neither spatial association nor stimulus timing
identifies the cause of any pupil response.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import pandas as pd


COLORS = {"left": "#2563eb", "right": "#dd6b20"}


def _display_indices(n, limit=10000):
    return np.unique(np.linspace(0, n-1, min(n, limit), dtype=int))


def plot_timeline(rec, features, events, target):
    frame = rec.samples
    t = frame.time_s.to_numpy(dtype=float)
    ids = _display_indices(len(t))
    left = frame.pupildiameter_left.to_numpy(dtype=float)
    right = frame.pupildiameter_right.to_numpy(dtype=float)
    gaze_x = features.gaze_x.to_numpy(dtype=float)
    gaze_y = features.gaze_y.to_numpy(dtype=float)
    axis_l = features.axis_deflection_left_deg.to_numpy(dtype=float)
    axis_r = features.axis_deflection_right_deg.to_numpy(dtype=float)

    fig, axes = plt.subplots(4, 1, figsize=(15, 9), sharex=True,
                             constrained_layout=True)
    axes[0].plot(t[ids], left[ids], color=COLORS["left"], lw=.65, label="Left")
    axes[0].plot(t[ids], right[ids], color=COLORS["right"], lw=.65, alpha=.8, label="Right")
    axes[0].set_ylabel("Pupil (mm)")
    axes[0].legend(loc="upper right", ncol=2)
    delta = left-right
    axes[1].plot(t[ids], delta[ids], color="#6d28d9", lw=.65)
    axes[1].axhline(0, color="gray", lw=.6)
    axes[1].set_ylabel("Left - right (mm)")
    axes[2].plot(t[ids], gaze_x[ids], color="#2563eb", label="Gaze x", lw=.65)
    axes[2].plot(t[ids], gaze_y[ids], color="#dd6b20", label="Gaze y", lw=.65)
    axes[2].set_ylabel("Gaze (pixel)")
    axes[2].legend(loc="upper right", ncol=2)
    axes[3].plot(t[ids], axis_l[ids], color=COLORS["left"], lw=.65)
    axes[3].plot(t[ids], axis_r[ids], color=COLORS["right"], lw=.65)
    axes[3].set_ylabel("Axis deflection (deg)")
    axes[3].set_xlabel("Reconstructed segment time (s)")
    if len(events) <= 60:
        for event in events:
            a, b = event["onset_s"], event["onset_s"]+event["duration_s"]
            for ax in axes:
                ax.axvspan(a, b, color="#d1d5db", alpha=.18, lw=0)
    fig.suptitle(f"{rec.participant} | {rec.task} | raw pupil and ocular geometry\n"
                 "Display decimated; statistical calculations use full samples",
                 fontsize=14)
    fig.savefig(target, dpi=155)
    plt.close(fig)


def plot_gaze_maps(gaze_bins, target):
    if gaze_bins.empty:
        return False
    fig, axes = plt.subplots(2, 2, figsize=(12, 10), constrained_layout=True)
    for row, eye in enumerate(("left", "right")):
        df = gaze_bins[gaze_bins.eye == eye]
        if df.empty:
            continue
        nbin = max(int(df.bin_x.max()), int(df.bin_y.max()))+1
        limits = (df.gaze_x_mid_px.min(), df.gaze_x_mid_px.max(),
                  df.gaze_y_mid_px.min(), df.gaze_y_mid_px.max())
        for col, (field, cmap, label, lo, hi) in enumerate((
            ("median_shift_mm", "coolwarm", "Median pupil - global median (mm)", -.5, .5),
            ("retained_fraction", "viridis", "Fraction passing baseline mask", 0, 1),
        )):
            mat = np.full((nbin, nbin), np.nan)
            for rr in df.itertuples():
                mat[int(rr.bin_y), int(rr.bin_x)] = getattr(rr, field)
            im = axes[row,col].imshow(
                mat, origin="lower", cmap=cmap, interpolation="nearest",
                vmin=lo, vmax=hi, aspect="auto", extent=limits)
            axes[row,col].set_title(f"{eye.capitalize()} | {label}")
            axes[row,col].set_xlabel("Gaze x (pixel)")
            axes[row,col].set_ylabel("Gaze y (pixel)")
            fig.colorbar(im, ax=axes[row,col], fraction=.046, pad=.03)
    fig.suptitle("Gaze-conditioned pupil geometry | unobserved/low-count bins blank",
                 fontsize=14)
    fig.savefig(target, dpi=155)
    plt.close(fig)
    return True


def _quantile_median_curve(ax, x, y, color, label, bins=12):
    good = np.isfinite(x) & np.isfinite(y)
    if good.sum() < 100:
        return
    xx, yy = x[good], y[good]
    edges = np.unique(np.quantile(xx, np.linspace(0, 1, bins+1)))
    if len(edges) < 4:
        return
    mids, med = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        group = (xx >= lo) & (xx <= hi)
        if group.sum() < 15:
            continue
        mids.append(float(np.median(xx[group])))
        med.append(float(np.median(yy[group])))
    ax.plot(mids, med, marker="o", color=color, lw=2, ms=4, label=label)


def plot_axis_dependence(rec, features, baseline, target):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)
    x = rec.samples
    for eye in ("left", "right"):
        pupil = x[f"pupildiameter_{eye}"].to_numpy(dtype=float)
        keep = ~baseline[f"{eye}_flagged"].to_numpy(dtype=bool)
        pupil = np.where(keep, pupil, np.nan)
        center = np.nanmedian(pupil) if np.isfinite(pupil).any() else 0.
        for ax, f in (
            (axes[0], f"axis_deflection_{eye}_deg"),
            (axes[1], f"center_displacement_{eye}_mm"),
        ):
            _quantile_median_curve(
                ax, features[f].to_numpy(dtype=float), pupil-center,
                COLORS[eye], eye.capitalize())
    a = x.pupildiameter_left.to_numpy(dtype=float)
    b = x.pupildiameter_right.to_numpy(dtype=float)
    both = (~baseline.left_flagged.to_numpy(dtype=bool) &
            ~baseline.right_flagged.to_numpy(dtype=bool))
    disparity = np.where(both, a-b, np.nan)
    _quantile_median_curve(axes[2],
                           features.gaze_eccentricity_px.to_numpy(dtype=float),
                           np.abs(disparity), "#6d28d9",
                           "|Left - right|")
    axes[0].set(xlabel="Optical-axis deviation from median (deg)",
                ylabel="Median pupil shift (mm)",
                title="Orientation sensitivity")
    axes[1].set(xlabel="Eyeball-center displacement (mm)",
                ylabel="Median pupil shift (mm)",
                title="Center tracking sensitivity")
    axes[2].set(xlabel="Distance from median gaze (pixel)",
                ylabel="Median |interocular difference| (mm)",
                title="Gaze eccentricity vs disagreement")
    for ax in axes:
        ax.legend(fontsize=8)
        ax.grid(alpha=.15)
    fig.suptitle("Descriptive geometry associations — not causal calibration", fontsize=13)
    fig.savefig(target, dpi=155)
    plt.close(fig)


def _choose_window(t, events, seconds=25.0):
    for event in events:
        if event.get("trial_type") == "artefact" and t[0] <= event["onset_s"] <= t[-1]:
            return max(float(t[0]), float(event["onset_s"])-2.)
    return float(t[0] + max(0., (t[-1]-t[0]-seconds)/2))


def plot_mask_comparison(rec, cleaned, events, target, seconds=25.0):
    t = rec.samples.time_s.to_numpy(dtype=float)
    start = _choose_window(t, events, seconds=seconds)
    visible = np.flatnonzero((t >= start) & (t <= start+seconds))
    if visible.size == 0:
        return False
    ids = visible[_display_indices(len(visible), 5000)]
    methods = list(cleaned)
    rows = []
    labels = []
    for method in methods:
        for eye in ("left", "right"):
            name = f"pupildiameter_{eye}"
            original = rec.samples[name].to_numpy(dtype=float)
            output = cleaned[method][name].to_numpy(dtype=float)
            rejected = np.isfinite(original) & ~np.isfinite(output)
            missing = ~np.isfinite(original)
            rows.append(np.where(missing[ids], 2, rejected[ids].astype(int)))
            labels.append(f"{method.replace('mask_', '')} | {eye[0].upper()}")
    matrix = np.vstack(rows).astype(int)
    fig, axes = plt.subplots(2, 1, figsize=(15, max(6, 3+len(rows)*.27)),
                             gridspec_kw={"height_ratios": [2, 3]},
                             sharex=True, constrained_layout=True)
    for eye in ("left", "right"):
        vals = rec.samples[f"pupildiameter_{eye}"].to_numpy(dtype=float)
        axes[0].plot(t[ids], vals[ids], lw=.75, color=COLORS[eye], label=eye)
    axes[0].legend(ncol=2)
    axes[0].set_ylabel("Original diameter (mm)")
    axes[0].set_title("Raw observations; all methods evaluated on the same samples")
    cmap = ListedColormap(["#f4f4f5", "#be123c", "#9ca3af"])
    axes[1].imshow(matrix, aspect="auto", interpolation="nearest", cmap=cmap,
                   vmin=-.5, vmax=2.5,
                   extent=(t[ids[0]], t[ids[-1]], len(labels)-.5, -.5))
    axes[1].set_yticks(np.arange(len(labels)), labels=labels, fontsize=8)
    axes[1].set_xlabel("Reconstructed segment time (s)")
    axes[1].set_title("Red = newly absent observed sample; gray = already missing; raw is unmasked")
    fig.savefig(target, dpi=160)
    plt.close(fig)
    return True


def plot_event_windows(rec, features, events, target, max_events=6):
    relevant = [event for event in events if event.get("trial_type") == "artefact"]
    if not relevant:
        return False
    relevant = relevant[:max_events]
    t = rec.samples.time_s.to_numpy(dtype=float)
    fig, axes = plt.subplots(len(relevant), 3, figsize=(16, max(3, 2.5*len(relevant))),
                             squeeze=False, constrained_layout=True)
    for k, event in enumerate(relevant):
        left = float(event["onset_s"])
        right = min(float(t[-1]), left + max(float(event["duration_s"]), 2.))
        ids = np.flatnonzero((t >= left-1) & (t <= right+1))
        ids = ids[_display_indices(len(ids), 3000)] if ids.size else ids
        if ids.size == 0:
            continue
        rel = t[ids]-left
        for eye in ("left", "right"):
            axes[k,0].plot(rel, rec.samples[f"pupildiameter_{eye}"].to_numpy()[ids],
                            color=COLORS[eye], lw=.8, label=eye)
            axes[k,2].plot(rel, features[f"axis_deflection_{eye}_deg"].to_numpy()[ids],
                            color=COLORS[eye], lw=.8)
        for name, color in (("gaze_x", "#2563eb"), ("gaze_y", "#dd6b20")):
            axes[k,1].plot(rel, features[name].to_numpy()[ids],
                            color=color, lw=.8, label=name)
        for ax in axes[k]:
            ax.axvline(0., color="black", ls="--", alpha=.65, lw=.8)
            ax.axvspan(0., event["duration_s"], color="#d4d4d8", alpha=.22)
            ax.set_xlabel("Seconds since instruction onset")
        axes[k,0].set_ylabel("Diameter (mm)")
        axes[k,1].set_ylabel("Gaze (pixel)")
        axes[k,2].set_ylabel("Axis deflection (deg)")
        axes[k,0].set_title(str(event["label"])[:65], fontsize=9)
    fig.suptitle("Instruction-aligned windows | event times from segment metadata", fontsize=13)
    fig.savefig(target, dpi=155)
    plt.close(fig)
    return True


def plot_method_geometry(method_bins, target):
    if method_bins.empty:
        return False
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    for ax, eye in zip(axes, ("left", "right")):
        sub = method_bins[method_bins.eye == eye]
        for method, g in sub.groupby("method"):
            g = g.sort_values("eccentricity_bin")
            ax.plot(g.median_eccentricity_px, g.rejected_observed_pct, marker=".",
                    lw=1.4, label=method.replace("mask_", ""))
        ax.set(xlabel="Median distance from median gaze (pixel)",
               ylabel="Rejected originally observed samples (%)",
               title=f"{eye.capitalize()} eye")
        ax.grid(alpha=.18)
    axes[1].legend(fontsize=7, loc="center left", bbox_to_anchor=(1, .5))
    fig.suptitle("Geometric dependence of method rejection | descriptive", fontsize=13)
    fig.savefig(target, dpi=155, bbox_inches="tight")
    plt.close(fig)
    return True
