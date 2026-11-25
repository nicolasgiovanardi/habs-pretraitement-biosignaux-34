"""Artifact reduction, preservation, availability and synthetic probes."""
import numpy as np
import pandas as pd
from pathlib import Path
from src.pupillometry.config import BATCH_PIPELINES, EYES
from src.pupillometry.clear import clean_pupil
from src.pupillometry.curvature import speed, speed_threshold


def window_availability(t, valid, duration_s=2.0, min_fraction=0.8):
    """Nonoverlapping complete windows with enough finite pupil observations."""
    t = np.asarray(t, float)
    valid = np.asarray(valid, bool)
    if (len(t) < 2 or valid.shape != t.shape or not np.isfinite(t).all()
            or np.any(np.diff(t) <= 0)):
        raise ValueError("Need matching, finite, increasing sample times")
    dt = float(np.median(np.diff(t)))
    n_windows = max(0, int(np.floor((t[-1] - t[0] + dt) / duration_s + 1e-9)))
    idx = np.floor((t - t[0]) / duration_s).astype(int)
    inside = (idx >= 0) & (idx < n_windows)
    total = np.bincount(idx[inside], minlength=n_windows)
    kept = np.bincount(idx[inside & valid], minlength=n_windows)
    usable = int(np.count_nonzero((total > 0) & (kept >= min_fraction * total)))
    starts = np.r_[0, np.flatnonzero(np.diff(valid)) + 1]
    stops = np.r_[starts[1:], len(valid)]
    longest_valid = max((t[b-1]-t[a]+dt for a, b in zip(starts, stops)
                         if valid[a]), default=0.)
    longest_missing = max((t[b-1]-t[a]+dt for a, b in zip(starts, stops)
                           if not valid[a]), default=0.)
    return dict(total_2s_windows=n_windows, usable_2s_windows=usable,
                usable_2s_window_pct=(100*usable/n_windows if n_windows else np.nan),
                longest_valid_run_s=float(longest_valid),
                longest_missing_run_s=float(longest_missing))


def _gap_sites(t, baseline, common_truth, duration_s, max_sites=16):
    """Fixed synthetic gaps: baseline-valid guard and unanimous core acceptance."""
    dt = float(np.median(np.diff(t)))
    size = max(2, round(duration_s / dt))
    guard = max(3, round(0.25 / dt))
    stride = max(size + 2*guard, round(1.5 / dt))
    out = []
    for center in range(guard+size, len(t)-guard-size, stride):
        a = center - size//2
        b = a + size
        if baseline[a-guard:b+guard].all() and common_truth[a:b].all():
            out.append((a, b))
    if len(out) > max_sites:
        out = [out[i] for i in np.linspace(0, len(out)-1, max_sites).astype(int)]
    return out


def synthetic_gap_rows(rec, retained, durations_s=(0.1, 0.2), max_sites=16,
                       max_bridge_s=0.5):
    """Common held-out spans evaluated with identical linear interpolation.

    Sites are selected once per recording-eye and span duration; a method may
    fail to reconstruct when valid boundary observations are unavailable.
    Conditional reconstruction errors must be reported with success fractions.
    """
    t = rec.samples.time_s.to_numpy(dtype=float)
    n = len(t)
    index = np.arange(n)
    rows = []
    for eye in EYES:
        raw = rec.samples[f"pupildiameter_{eye}"].to_numpy(dtype=float)
        baseline = np.asarray(retained["mask_only"][eye], bool) & np.isfinite(raw)
        common_truth = np.logical_and.reduce(
            [np.asarray(retained[method][eye], bool) for method in BATCH_PIPELINES])
        for duration in durations_s:
            sites = _gap_sites(t, baseline, common_truth, duration, max_sites)
            for method in BATCH_PIPELINES:
                keep = np.asarray(retained[method][eye], bool) & np.isfinite(raw)
                previous = np.maximum.accumulate(np.where(keep, index, -1))
                following = np.minimum.accumulate(np.where(keep, index, n)[::-1])[::-1]
                squared = absolute = 0.
                samples = succeeded = 0
                for a, b in sites:
                    left = previous[a-1]
                    right = following[b]
                    if (left < 0 or right == n or t[a]-t[left] > max_bridge_s
                            or t[right]-t[b-1] > max_bridge_s):
                        continue
                    estimated = np.interp(t[a:b], [t[left], t[right]], [raw[left], raw[right]])
                    error = estimated - raw[a:b]
                    squared += float(np.dot(error, error))
                    absolute += float(np.abs(error).sum())
                    samples += b-a
                    succeeded += 1
                rows.append(dict(
                    participant=rec.participant, recording=rec.path.stem,
                    task=rec.task, eye=eye, method=method, gap_duration_s=duration,
                    eligible_gaps=len(sites), reconstructed_gaps=succeeded,
                    scored_samples=samples, squared_error_sum=squared,
                    absolute_error_sum=absolute,
                    reconstruction_success_pct=(100*succeeded/len(sites)
                                                if sites else np.nan),
                    reconstruction_rmse_mm=(np.sqrt(squared/samples)
                                            if samples else np.nan),
                    reconstruction_mae_mm=(absolute/samples if samples else np.nan)))
    return rows


def synthetic_pulse_rows(rec, retained, config, amplitude_mm=0.25,
                         half_width_s=1., max_sites=8, methods=BATCH_PIPELINES):
    """Inject nonoverlapping 2-second shared binocular smooth pulses.

    One additional pass over all nine masks per recording. Newly lost
    observations are measured against each method's original mask.
    """
    frame = rec.samples
    t = frame.time_s.to_numpy(dtype=float)
    dt = float(np.median(np.diff(t)))
    radius = max(3, round(half_width_s/dt))
    stride = max(2*radius+1, round(4.*half_width_s/dt))
    baseline = (np.asarray(retained["mask_only"]["left"], bool)
                & np.asarray(retained["mask_only"]["right"], bool))
    safe = baseline.copy()
    minimum = getattr(config, "diameter_min_mm", 1.0) + amplitude_mm
    maximum = getattr(config, "diameter_max_mm", 9.0) - amplitude_mm
    for eye in EYES:
        original = frame[f"pupildiameter_{eye}"].to_numpy(dtype=float)
        safe &= np.isfinite(original) & (original >= minimum) & (original <= maximum)
    centers = [c for c in range(radius+1, len(t)-radius-1, stride)
               if safe[c-radius-1:c+radius+2].all()]
    if len(centers) > max_sites:
        centers = [centers[i] for i in np.linspace(0, len(centers)-1, max_sites).astype(int)]
    wave = np.zeros(len(t), dtype=float)
    for c in centers:
        ids = np.arange(c-radius, c+radius+1)
        distance = (t[ids]-t[c])/half_width_s
        wave[ids] += amplitude_mm * np.cos(np.clip(distance, -1, 1)*np.pi/2)**2
    injected = frame.copy()
    for eye in EYES:
        injected[f"pupildiameter_{eye}"] = (
            frame[f"pupildiameter_{eye}"].to_numpy(dtype=float)+wave)
    rows = []
    for method in methods:
        output = clean_pupil(injected, method, config) if centers else None
        for eye in EYES:
            x = frame[f"pupildiameter_{eye}"].to_numpy(dtype=float)
            baseline_keep = np.asarray(retained[method][eye], bool) & np.isfinite(x)
            if centers:
                y = output[f"pupildiameter_{eye}"].to_numpy(dtype=float)
                after_keep = np.isfinite(y)
            else:
                y = np.full(len(t), np.nan)
                after_keep = np.zeros(len(t), dtype=bool)
            eligible = baseline_keep & (wave > 1e-12)
            denominator = int(eligible.sum())
            newly_lost = int(np.count_nonzero(eligible & ~after_keep))
            centers_valid = [c for c in centers if baseline_keep[c]]
            center_kept = sum(bool(after_keep[c]) for c in centers_valid)
            amp_errors, time_errors = [], []
            for c in centers:
                left, right = c-radius, c+radius+1
                valid = (baseline_keep[left:right] & after_keep[left:right]
                         & (wave[left:right] > 1e-12))
                if not valid.any():
                    continue
                ids = np.flatnonzero(valid)+left
                delta = y[ids]-x[ids]
                peak = int(np.argmax(delta))
                amp_errors.append(abs(float(delta[peak])-amplitude_mm))
                time_errors.append(abs(float(t[ids[peak]]-t[c])))
            rows.append(dict(
                participant=rec.participant, recording=rec.path.stem,
                task=rec.task, eye=eye, method=method, injected_pulses=len(centers),
                baseline_valid_pulse_samples=denominator,
                newly_rejected_pulse_samples=newly_lost,
                new_pulse_rejection_pct=(100*newly_lost/denominator
                                         if denominator else np.nan),
                baseline_valid_pulse_peaks=len(centers_valid),
                retained_pulse_peaks=center_kept,
                pulse_peak_retention_pct=(100*center_kept/len(centers_valid)
                                          if centers_valid else np.nan),
                measurable_pulses=len(amp_errors),
                amplitude_abs_error_sum_mm=float(sum(amp_errors)),
                peak_time_abs_error_sum_s=float(sum(time_errors)),
                amplitude_mae_mm=(float(np.mean(amp_errors)) if amp_errors else np.nan),
                peak_time_mae_s=(float(np.mean(time_errors)) if time_errors else np.nan)))
    return rows


def summarize_preservation(out_dir):
    """Aggregate within participant before averaging over participants."""
    out_dir = Path(out_dir)
    gap = pd.read_csv(out_dir/"synthetic_gaps.csv")
    pulse = pd.read_csv(out_dir/"synthetic_pulses.csv")
    quality = pd.read_csv(out_dir/"comparison.csv")
    rows = []
    for method in BATCH_PIPELINES:
        row = quality.loc[quality.method.eq(method)].iloc[0].to_dict()
        g = gap.loc[gap.method.eq(method)]
        for duration, tag in ((0.1, "100ms"), (0.2, "200ms")):
            d = g.loc[np.isclose(g.gap_duration_s, duration)]
            participant = d.groupby("participant", as_index=False)[[
                "eligible_gaps", "reconstructed_gaps", "scored_samples",
                "squared_error_sum", "absolute_error_sum"]].sum()
            e = participant.eligible_gaps.to_numpy(float)
            k = participant.reconstructed_gaps.to_numpy(float)
            n = participant.scored_samples.to_numpy(float)
            row[f"gap_{tag}_success_pct_participant_mean"] = (
                float(np.mean(100*k[e>0]/e[e>0])) if np.any(e>0) else np.nan)
            row[f"gap_{tag}_rmse_mm_participant_mean"] = (
                float(np.mean(np.sqrt(participant.squared_error_sum[n>0]/n[n>0])))
                if np.any(n>0) else np.nan)
            row[f"gap_{tag}_mae_mm_participant_mean"] = (
                float(np.mean(participant.absolute_error_sum[n>0]/n[n>0]))
                if np.any(n>0) else np.nan)
            row[f"gap_{tag}_participants_scored"] = int(np.count_nonzero(n>0))
        p = pulse.loc[pulse.method.eq(method)].groupby("participant", as_index=False)[[
            "baseline_valid_pulse_samples", "newly_rejected_pulse_samples",
            "baseline_valid_pulse_peaks", "retained_pulse_peaks", "measurable_pulses",
            "amplitude_abs_error_sum_mm", "peak_time_abs_error_sum_s"]].sum()
        e = p.baseline_valid_pulse_samples.to_numpy(float)
        q = p.baseline_valid_pulse_peaks.to_numpy(float)
        n = p.measurable_pulses.to_numpy(float)
        row["new_pulse_rejection_pct_participant_mean"] = (
            float(np.mean(100*p.newly_rejected_pulse_samples[e>0]/e[e>0]))
            if np.any(e>0) else np.nan)
        row["pulse_peak_retention_pct_participant_mean"] = (
            float(np.mean(100*p.retained_pulse_peaks[q>0]/q[q>0]))
            if np.any(q>0) else np.nan)
        row["pulse_amplitude_mae_mm_participant_mean"] = (
            float(np.mean(p.amplitude_abs_error_sum_mm[n>0]/n[n>0]))
            if np.any(n>0) else np.nan)
        row["pulse_peak_time_mae_s_participant_mean"] = (
            float(np.mean(p.peak_time_abs_error_sum_s[n>0]/n[n>0]))
            if np.any(n>0) else np.nan)
        row["pulse_participants_scored"] = int(np.count_nonzero(e>0))
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(out_dir/"three_pillars.csv", index=False)
    columns = ["method", "retained_pct_participant_mean",
               "residual_discontinuity_rate_per_min_participant_mean",
               "jump_coverage_pct_participant_mean",
               "new_pulse_rejection_pct_participant_mean",
               "gap_100ms_success_pct_participant_mean",
               "gap_100ms_rmse_mm_participant_mean"]
    def fmt(value):
        return f"{value:.3f}" if pd.notna(value) else "N/A"
    table = ["| "+" | ".join(columns)+" |",
             "| "+" | ".join(["---"]*len(columns))+" |"]
    for entry in summary[columns].itertuples(index=False, name=None):
        table.append("| "+" | ".join(str(entry[0]) if j == 0 else fmt(value)
                                     for j, value in enumerate(entry))+" |")
    report = [
        "# Three-pillar pupil preprocessing evaluation", "",
        "Artifact reduction: residual extreme-speed episodes/min and raw jump coverage.",
        "Signal preservation: incremental rejection of synthetic smooth binocular",
        "pulses, plus conditional RMSE/MAE of a common linear interpolation",
        "on held-out baseline-valid gaps. The nine detectors do not interpolate.",
        "Data availability: originally observed retention, output finite coverage,",
        "and non-overlapping two-second windows with >=80% finite samples.", "",
        "No video or emotion timestamps are used; the released pupil stream",
        "cannot be assumed aligned to movie frames. No accuracy against natural",
        "artifact ground truth or real evoked-response preservation is claimed.", "",
        *table, "",
        "Undefined scores mean no eligible or evaluable synthetic events.",
        "All reported averages are participant-balanced; gap error is conditional",
        "on a successful interpolation and must be paired with success rate.", "",
    ]
    (out_dir/"three_pillars.md").write_text("\n".join(report), encoding="utf-8")
    return summary


def jump_coverage(t, x, threshold, removed):
    finite = np.isfinite(x)
    edges = finite[:-1] & finite[1:]
    jumps = np.zeros(len(t) - 1, dtype=bool)
    if np.isfinite(threshold):
        difference = np.diff(x)
        jumps[edges] = np.abs(difference[edges] / np.diff(t)[edges]) > threshold
    starts = np.flatnonzero(jumps & ~np.r_[False, jumps[:-1]])
    stops = np.flatnonzero(jumps & ~np.r_[jumps[1:], False]) + 1
    intact = ~(removed[:-1] | removed[1:])
    prefix = np.r_[0, intact.cumsum()]
    covered = int(np.count_nonzero(prefix[starts] == prefix[stops]))
    total = len(starts)
    return total, covered, (100 * covered / total if total else np.nan)


def discontinuities(t, x, threshold):
    """Adjacent finite-pair speed episodes per minute of usable pair exposure."""
    dt = np.diff(t)
    pairs = np.isfinite(x[:-1]) & np.isfinite(x[1:])
    exposure = dt[pairs].sum()
    jumps = np.zeros(len(dt), dtype=bool)
    if np.isfinite(threshold):
        jumps[pairs] = np.abs(np.diff(x)[pairs] / dt[pairs]) > threshold
    count = int(np.count_nonzero(jumps & ~np.r_[False, jumps[:-1]]))
    ok = exposure > 0 and np.isfinite(threshold)
    return dict(
        residual_discontinuities=count if ok else np.nan,
        residual_discontinuity_rate_per_min=60 * count / exposure if ok else np.nan,
        evaluated_pair_duration_s=exposure,
    )


def quality_summary(recording, cleaned, pipeline, config):
    t = cleaned.time_s.to_numpy(dtype=float)
    rows = []
    for eye in EYES:
        original = recording.samples[f"pupildiameter_{eye}"].to_numpy(dtype=float)
        output = cleaned[f"pupildiameter_{eye}"].to_numpy(dtype=float)
        observed = np.isfinite(original)
        retained = observed & np.isfinite(output)
        removed = observed & ~retained
        raw_speed = speed(t, original)
        output_speed = speed(t, output)
        threshold = speed_threshold(raw_speed, config.speed_mad_multiplier)
        total, covered, pct = jump_coverage(t, original, threshold, removed)
        n = int(observed.sum())
        k = int(retained.sum())
        rows.append(dict(
            recording=recording.path.stem,
            participant=recording.participant,
            task=recording.task,
            method=pipeline, eye=eye,
            observed_samples=n, retained_samples=k,
            retained_pct=100 * k / n if n else np.nan,
            raw_jump_episodes=total, covered_jump_episodes=covered,
            jump_coverage_pct=pct,
            **discontinuities(t, output, threshold),
            **window_availability(t, np.isfinite(output)),
            input_present_fraction=float(observed.mean()),
            flagged_fraction=float(cleaned[f"{eye}_flagged"].mean()),
            interpolated_fraction=float(cleaned[f"{eye}_interpolated"].mean()),
            output_present_fraction=float(np.isfinite(output).mean()),
            input_missing_pct=100 * (~observed).mean(),
            output_missing_pct=100 * (~np.isfinite(output)).mean(),
            rejected_observed_pct=100 * (n-k) / n if n else np.nan,
            unchanged_retained_pct=(100 * np.mean(output[retained] == original[retained])
                                    if k else np.nan),
            median_abs_speed_mm_s=float(np.median(output_speed)) if len(output_speed) else np.nan,
            p95_abs_speed_mm_s=float(np.quantile(output_speed, 0.95))
                               if len(output_speed) else np.nan,
            speed_outlier_threshold_mm_s=threshold,
            speed_outlier_pct=(100 * (output_speed > threshold).mean()
                               if len(output_speed) and np.isfinite(threshold) else np.nan),
        ))
    return rows


def artifact_probes(rec, retained, config):
    frame = rec.samples
    t = frame.time_s.to_numpy()
    fs = 1 / np.median(np.diff(t))
    flank = max(1, round(.1 * fs))
    pad = round(fs / 2) + flank + 2
    good = retained["mask_only"]["left"] & retained["mask_only"]["right"]
    candidates = [c for c in range(pad, len(t)-pad, 3*pad) if good[c-pad:c+pad+1].all()]
    centres = np.array(candidates, dtype=int)
    if len(centres) > 16:
        centres = centres[np.linspace(0, len(centres)-1, 16, dtype=int)]
    rows = []
    for scenario, duration, shared in (("unilateral_spike", 0, False), ("shared_spike", 0, True),
                                       ("step_100ms", .1, False), ("step_1s", 1., False)):
        width = max(1, round(duration * fs))
        spans = centres[:, None] - width//2 + np.arange(width)
        neighbours = np.column_stack((spans[:, :1] - np.arange(1, flank+1),
                                      spans[:, -1:] + np.arange(1, flank+1)))
        # Balance polarity independently of which eye receives the disturbance.
        site = np.arange(len(centres))
        signs = np.where(site % 2, -1, 1)
        target = site // 2 % 2
        altered = frame.copy()
        for i, eye in enumerate(EYES):
            selected = (target == i) | shared
            x = frame[f"pupildiameter_{eye}"].to_numpy().copy()
            x[spans[selected]] += .6 * signs[selected, None]
            altered[f"pupildiameter_{eye}"] = x
        for method in BATCH_PIPELINES:
            output = clean_pupil(altered, method, config)
            for i, eye in enumerate(EYES):
                before = retained[method][eye]
                newly = before & ~np.isfinite(output[f"pupildiameter_{eye}"].to_numpy())
                for sign in (-1, 1):
                    for injected in ([True] if shared else [True, False]):
                        idx = (signs == sign) & (((target == i) | shared) == injected)
                        event = newly[spans[idx]]
                        rows.append(dict(participant=rec.participant, recording=rec.path.stem,
                            method=method, eye=eye, scenario=scenario, sign=sign,
                            injected_eye=injected, events=int(idx.sum()),
                            detected=int(event.any(axis=1).sum()), affected_samples=event.size,
                            affected_rejected=int(event.sum()), center_rejected=int(newly[centres[idx]].sum()),
                            retained_flank_samples=int(before[neighbours[idx]].sum()),
                            flank_rejected=int(newly[neighbours[idx]].sum())))
    return rows
