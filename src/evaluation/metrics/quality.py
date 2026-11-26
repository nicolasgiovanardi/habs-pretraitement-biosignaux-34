"""Artifact reduction, preservation, availability and synthetic probes."""
import numpy as np
from src.pupillometry.clear import clean_pupil
from src.pupillometry.config import BATCH_PIPELINES, EYES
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
