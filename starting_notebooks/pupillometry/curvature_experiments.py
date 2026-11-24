"""Curvature ablation and scaling experiments for HABS pupil preprocessing."""
import argparse
from time import sleep
from collections import defaultdict
from fractions import Fraction
import json
from pathlib import Path
import zlib

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from scipy.signal import resample_poly

from .config import PupilConfig
from .data.loader import discover_recordings, load_pupil_recording, MissingOculometryError
from .evaluation.artefact_reduction import jump_coverage, discontinuities
from .processing.masking import artefact_mask
from .processing.robust import curvature_error, speed, speed_threshold
from .validation.run import PILOT


THRESHOLDS_MM = (0.05, 0.10, 0.15, 0.20, 0.293, 0.40, 0.60, 0.80)
TARGET_RATES_HZ = (50, 75, 100, 125, 150)
AMPLITUDES_MM = (0.05, 0.10, 0.20, 0.293, 0.40, 0.50, 0.75, 1.00)
DURATIONS_S = (0.025, 0.05, 0.10, 0.25, 0.50)
WINDOW_POINTS = (3, 5, 7, 9)
NOISE_FRACTIONS = (0.0, 0.01, 0.02, 0.05, 0.10)
MISSING_FRACTIONS = (0.01, 0.05, 0.10, 0.20)
BLOCK_GAPS_S = (0.05, 0.10, 0.20, 0.50)
TARGET_RETENTION = (97, 98, 99)
CURVATURE_THRESHOLD_MM = 0.293


def _runs(mask):
    mask = np.asarray(mask, dtype=bool)
    starts = np.flatnonzero(mask & ~np.r_[False, mask[:-1]])
    stops = np.flatnonzero(mask & ~np.r_[mask[1:], False]) + 1
    return list(zip(starts, stops))


def _base_signal(t, x, config):
    base_invalid = artefact_mask(t, x, config)
    valid = np.isfinite(x) & ~base_invalid
    score = curvature_error(t, np.where(valid, x, np.nan))
    return base_invalid, valid, score


def _quality(t, x, base_invalid, score, threshold, config):
    observed = np.isfinite(x)
    extra = np.isfinite(score) & (score > threshold)
    removed = base_invalid | extra
    retained = observed & ~removed
    output = x.copy()
    output[removed] = np.nan
    raw_limit = speed_threshold(speed(t, x), config.speed_mad_multiplier)
    total, covered, coverage = jump_coverage(t, x, raw_limit, removed)
    residual = discontinuities(t, output, raw_limit)
    return dict(
        threshold_mm=float(threshold),
        observed_samples=int(observed.sum()),
        baseline_valid_samples=int((observed & ~base_invalid).sum()),
        score_eligible_samples=int(np.isfinite(score).sum()),
        retained_samples=int(retained.sum()),
        retained_pct=(100*retained.sum()/observed.sum() if observed.any() else np.nan),
        curvature_rejected_samples=int(extra.sum()),
        curvature_rejected_pct=(100*extra.sum()/observed.sum() if observed.any() else np.nan),
        raw_jump_episodes=total, covered_jump_episodes=covered,
        jump_coverage_pct=coverage,
        residual_discontinuities=residual["residual_discontinuities"],
        residual_jumps_per_min=residual["residual_discontinuity_rate_per_min"],
        valid_pair_exposure_s=residual["evaluated_pair_duration_s"],
        score_eligible_pct=(100*np.isfinite(score).sum()/
                            max(1, (observed & ~base_invalid).sum())),
    )


def _score_at(t, x, valid, indices):
    """Evaluate the production three-point residual only at requested centers."""
    indices = np.asarray(indices, dtype=int)
    result = np.full(len(indices), np.nan)
    good = (indices > 0) & (indices < len(x)-1)
    pos = np.flatnonzero(good)
    if not len(pos):
        return result
    i = indices[pos]
    good_local = valid[i-1] & valid[i] & valid[i+1]
    pos = pos[good_local]
    i = indices[pos]
    if len(i):
        w = (t[i]-t[i-1])/(t[i+1]-t[i-1])
        predicted = x[i-1] + w*(x[i+1]-x[i-1])
        result[pos] = np.abs(x[i]-predicted)
    return result


def _select_sites(t, valid, score, threshold, max_sites=4, guard_s=0.75):
    dt = float(np.median(np.diff(t)))
    guard = max(4, int(np.ceil(guard_s/dt)))
    stride = max(2*guard+1, int(round(1.5/dt)))
    candidates = []
    for center in range(guard+1, len(t)-guard-1, stride):
        lo, hi = center-guard, center+guard+1
        if (valid[lo:hi].all() and np.isfinite(score[lo:hi]).all()
                and np.all(score[lo:hi] <= threshold)):
            candidates.append(center)
    if len(candidates) > max_sites:
        candidates = [candidates[i] for i in
                      np.linspace(0, len(candidates)-1, max_sites).astype(int)]
    return candidates


def threshold_rows(rec, eye, t, x, base_invalid, valid, score, config):
    return [dict(participant=rec.participant, recording=rec.path.stem,
                 task=rec.task, eye=eye,
                 **_quality(t, x, base_invalid, score, threshold, config))
            for threshold in THRESHOLDS_MM]


def artifact_sensitivity_rows(rec, eye, t, x, valid, score, config, max_sites=4):
    """Positive/negative impulse, step, ramp and oscillation sensitivity."""
    dt = float(np.median(np.diff(t)))
    fs = 1.0/dt
    sites = _select_sites(t, valid, score, CURVATURE_THRESHOLD_MM, max_sites)
    flank = max(1, int(round(0.10*fs)))
    conditions = []
    for amplitude in AMPLITUDES_MM:
        conditions.append(("impulse", amplitude, dt))
        for duration in DURATIONS_S:
            for shape in ("step", "ramp", "oscillation"):
                conditions.append((shape, amplitude, duration))
    rows = []
    for shape, amplitude, duration in conditions:
        for sign in (-1, 1):
            altered = x.copy()
            event_specs = []
            for center in sites:
                width = 1 if shape == "impulse" else max(2, int(round(duration*fs)))
                lo = max(1, center-width//2)
                hi = min(len(x)-1, lo+width)
                if hi <= lo:
                    continue
                if shape == "impulse":
                    altered[center] += sign*amplitude
                elif shape == "step":
                    altered[lo:hi] += sign*amplitude
                elif shape == "ramp":
                    altered[lo:hi] += sign*amplitude*np.linspace(0., 1., hi-lo)
                else:
                    altered[lo:hi] += sign*amplitude*np.sin(np.linspace(0., 2*np.pi, hi-lo))
                event_specs.append((center, lo, hi))
            impacted = sorted({i for _, lo, hi in event_specs
                               for i in range(max(1, lo-flank), min(len(x)-1, hi+flank))})
            changed = _score_at(t, altered, valid, impacted)
            original = score[impacted]
            newly = np.isfinite(changed) & (changed > CURVATURE_THRESHOLD_MM)
            newly &= ~(np.isfinite(original) & (original > CURVATURE_THRESHOLD_MM))
            flag_by_index = dict(zip(impacted, newly))
            events = detected = center_lost = affected = affected_rejected = 0
            neighbor_samples = neighbor_rejected = 0
            for center, lo, hi in event_specs:
                event_indices = range(max(1, lo-flank), min(len(x)-1, hi+flank))
                event_detected = any(flag_by_index.get(i, False) for i in event_indices)
                events += 1
                detected += int(event_detected)
                center_lost += int(flag_by_index.get(center, False))
                event_samples = range(lo, hi)
                affected += len(event_samples)
                affected_rejected += sum(flag_by_index.get(i, False) for i in event_samples)
                left = range(max(1, lo-flank), lo)
                right = range(hi, min(len(x)-1, hi+flank))
                neighbor_samples += len(left)+len(right)
                neighbor_rejected += sum(flag_by_index.get(i, False) for i in left)
                neighbor_rejected += sum(flag_by_index.get(i, False) for i in right)
            rows.append(dict(
                participant=rec.participant, recording=rec.path.stem, task=rec.task,
                eye=eye, shape=shape, amplitude_mm=amplitude, duration_s=duration,
                sign=sign, eligible_events=events, detected_events=detected,
                detection_pct=(100*detected/events if events else np.nan),
                center_lost=center_lost,
                center_lost_pct=(100*center_lost/events if events else np.nan),
                affected_samples=affected, affected_rejected=affected_rejected,
                affected_rejected_pct=(100*affected_rejected/affected if affected else np.nan),
                neighbor_samples=neighbor_samples, neighbor_rejected=neighbor_rejected,
                neighbor_lost_pct=(100*neighbor_rejected/neighbor_samples
                                   if neighbor_samples else np.nan)))
    return rows

def local_linear_loo_score(t, x, valid, window_points):
    """Predict each center from a least-squares line fitted to neighbors only."""
    if window_points not in WINDOW_POINTS:
        raise ValueError(f"window_points must be one of {WINDOW_POINTS}")
    n = len(x)
    half = window_points//2
    score = np.full(n, np.nan)
    centers = np.arange(half, n-half)
    count = window_points-1
    sum_u = np.zeros(len(centers))
    sum_y = np.zeros(len(centers))
    sum_uu = np.zeros(len(centers))
    sum_uy = np.zeros(len(centers))
    eligible = valid[centers].copy()
    for offset in range(-half, half+1):
        if offset == 0:
            continue
        neighbor = centers+offset
        eligible &= valid[neighbor]
        u = t[neighbor]-t[centers]
        y = x[neighbor]
        sum_u += u
        sum_y += y
        sum_uu += u*u
        sum_uy += u*y
    denominator = count*sum_uu-sum_u*sum_u
    eligible &= denominator > np.finfo(float).eps
    if eligible.any():
        slope = (count*sum_uy[eligible]-sum_u[eligible]*sum_y[eligible])/denominator[eligible]
        intercept = (sum_y[eligible]-slope*sum_u[eligible])/count
        score[centers[eligible]] = np.abs(x[centers[eligible]]-intercept)
    return score


def neighborhood_rows(rec, eye, t, x, base_invalid, valid, config):
    scores = {w: local_linear_loo_score(t, x, valid, w) for w in WINDOW_POINTS}
    common = np.logical_and.reduce([np.isfinite(s) for s in scores.values()])
    observed = np.isfinite(x)
    remove_counts = {
        target: int(valid.sum())-int(round(observed.sum()*target/100))
        for target in TARGET_RETENTION
    }
    raw_limit = speed_threshold(speed(t, x), config.speed_mad_multiplier)
    rows = []
    for window, score in scores.items():
        for target in TARGET_RETENTION:
            remove_n = remove_counts[target]
            feasible = 0 <= remove_n <= int(common.sum())
            removed = base_invalid.copy()
            if feasible and remove_n:
                candidates = np.flatnonzero(common)
                order = np.argsort(-score[candidates], kind="stable")
                removed[candidates[order[:remove_n]]] = True
            if feasible:
                _, _, coverage = jump_coverage(t, x, raw_limit, removed)
                output = x.copy()
                output[removed] = np.nan
                residual = discontinuities(t, output, raw_limit)
                retained = int((observed & ~removed).sum())
            else:
                coverage = np.nan
                residual = {"residual_discontinuity_rate_per_min": np.nan}
                retained = 0
            rows.append(dict(
                participant=rec.participant, recording=rec.path.stem, eye=eye,
                window_points=window, target_retention_pct=target, feasible=feasible,
                common_eligible_samples=int(common.sum()),
                score_eligible_pct=100*np.isfinite(score).sum()/max(1, int(valid.sum())),
                retained_samples=retained,
                retained_pct=(100*retained/observed.sum()
                              if feasible and observed.any() else np.nan),
                jump_coverage_pct=coverage,
                residual_jumps_per_min=residual["residual_discontinuity_rate_per_min"]))
    return rows


def _condition_metrics(t, original_valid, available, values, threshold):
    score = curvature_error(t, np.where(available, values, np.nan))
    eligible = np.isfinite(score)
    rejected = eligible & (score > threshold)
    retained = available & ~rejected
    return dict(
        original_valid_samples=int(original_valid.sum()),
        available_samples=int(available.sum()),
        missing_samples=int((original_valid & ~available).sum()),
        score_eligible_samples=int(eligible.sum()),
        score_eligible_pct=(100*eligible.sum()/available.sum() if available.any() else np.nan),
        curvature_rejected_samples=int(rejected.sum()),
        retained_samples=int(retained.sum()),
        curvature_rejection_pct=(100*rejected.sum()/eligible.sum() if eligible.any() else np.nan),
        retained_of_original_valid_pct=(100*retained.sum()/original_valid.sum()
                                        if original_valid.any() else np.nan),
        missing_of_original_valid_pct=(100*(original_valid & ~available).sum()/original_valid.sum()
                                       if original_valid.any() else np.nan))


def noise_missingness_rows(rec, eye, t, x, valid, config, replicates=3, seed=42):
    rng = np.random.default_rng(seed)
    scale = float(np.std(x[valid])) if valid.any() else 0.
    rows = []
    for fraction in NOISE_FRACTIONS:
        for replicate in range(replicates):
            altered = x.copy()
            if valid.any() and fraction:
                altered[valid] += rng.normal(0., fraction*scale, valid.sum())
            metrics = _condition_metrics(t, valid, valid, altered, CURVATURE_THRESHOLD_MM)
            rows.append(dict(participant=rec.participant, recording=rec.path.stem,
                             eye=eye, perturbation="gaussian_noise", level=fraction,
                             level_unit="fraction_of_baseline_sd", replicate=replicate, **metrics))
    for fraction in MISSING_FRACTIONS:
        for replicate in range(replicates):
            available = valid.copy()
            candidates = np.flatnonzero(valid)
            count = min(len(candidates), int(round(fraction*len(candidates))))
            if count:
                available[rng.choice(candidates, size=count, replace=False)] = False
            metrics = _condition_metrics(t, valid, available, x, CURVATURE_THRESHOLD_MM)
            rows.append(dict(participant=rec.participant, recording=rec.path.stem,
                             eye=eye, perturbation="random_missingness", level=fraction,
                             level_unit="fraction_of_baseline_valid", replicate=replicate, **metrics))
    for duration in BLOCK_GAPS_S:
        for replicate in range(replicates):
            available = valid.copy()
            width = max(1, int(round(duration/np.median(np.diff(t)))))
            runs = [(a, b) for a, b in _runs(valid) if b-a >= width]
            if runs:
                a, b = runs[int(rng.integers(0, len(runs)))]
                start = int(rng.integers(a, b-width+1))
                available[start:start+width] = False
            metrics = _condition_metrics(t, valid, available, x, CURVATURE_THRESHOLD_MM)
            rows.append(dict(participant=rec.participant, recording=rec.path.stem,
                             eye=eye, perturbation="contiguous_gap", level=duration,
                             level_unit="seconds", replicate=replicate, **metrics))
    return rows


def sampling_rate_rows(rec, eye, t, x, valid, config):
    """Anti-aliased resampling; compare fixed and dt-squared thresholds."""
    fs_original = 1./float(np.median(np.diff(t)))
    rows = []
    for target_fs in TARGET_RATES_HZ:
        if target_fs >= fs_original*.99:
            continue
        ratio = Fraction(target_fs/fs_original).limit_denominator(1000)
        fixed = CURVATURE_THRESHOLD_MM
        scaled = CURVATURE_THRESHOLD_MM*(fs_original/target_fs)**2
        aggregates = {name: dict(eligible=0, rejected=0, events=0, detected=0,
                                 segments=0, pulse_samples=0, pulse_rejected=0)
                      for name in ("fixed", "dt_squared")}
        for start, stop in _runs(valid):
            if stop-start < 20:
                continue
            y = resample_poly(x[start:stop], ratio.numerator, ratio.denominator, padtype="line")
            if len(y) < 12:
                continue
            tt = t[start]+np.arange(len(y))/target_fs
            score = curvature_error(tt, y)
            eligible = np.isfinite(score)
            center = len(y)//2
            width = max(1, int(round(.05*target_fs)))
            lo, hi = center-width//2, center-width//2+width
            if lo < 2 or hi >= len(y)-2:
                continue
            altered = y.copy()
            altered[lo:hi] += 1.0
            idx = np.arange(lo-1, hi+1)
            altered_score = _score_at(tt, altered, np.ones(len(y), bool), idx)
            original_score = score[idx]

            pulse_half = max(2, int(round(target_fs)))
            pulse_lo, pulse_hi = center-pulse_half, center+pulse_half+1
            pulse_scores = None
            pulse_ids = np.array([], dtype=int)
            if pulse_lo > 1 and pulse_hi < len(y)-1:
                pulse_ids = np.arange(pulse_lo, pulse_hi)
                pulse_altered = y.copy()
                phase = np.clip((tt[pulse_ids]-tt[center]), -1., 1.)
                pulse_altered[pulse_ids] += .25*np.cos(phase*np.pi/2)**2
                pulse_scores = curvature_error(tt, pulse_altered)

            for name, threshold in (("fixed", fixed), ("dt_squared", scaled)):
                agg = aggregates[name]
                agg["eligible"] += int(eligible.sum())
                agg["rejected"] += int(np.count_nonzero(eligible & (score > threshold)))
                agg["segments"] += 1
                newly = (np.isfinite(altered_score) & (altered_score > threshold)
                         & ~(np.isfinite(original_score) & (original_score > threshold)))
                agg["events"] += 1
                agg["detected"] += int(newly.any())
                if pulse_scores is not None:
                    pulse_valid = np.isfinite(pulse_scores[pulse_ids])
                    pulse_new = (pulse_valid & (pulse_scores[pulse_ids] > threshold)
                                 & ~(np.isfinite(score[pulse_ids]) &
                                     (score[pulse_ids] > threshold)))
                    agg["pulse_samples"] += int(pulse_valid.sum())
                    agg["pulse_rejected"] += int(pulse_new.sum())
        for name, threshold in (("fixed", fixed), ("dt_squared", scaled)):
            agg = aggregates[name]
            rows.append(dict(
                participant=rec.participant, recording=rec.path.stem, eye=eye,
                original_rate_hz=fs_original, target_rate_hz=target_fs,
                threshold_strategy=name, threshold_mm=threshold,
                valid_segments=agg["segments"], eligible_scores=agg["eligible"],
                curvature_rejection_pct=(100*agg["rejected"]/agg["eligible"]
                                         if agg["eligible"] else np.nan),
                synthetic_50ms_step_events=agg["events"],
                synthetic_step_detection_pct=(100*agg["detected"]/agg["events"]
                                              if agg["events"] else np.nan),
                synthetic_smooth_pulse_samples=agg["pulse_samples"],
                smooth_pulse_rejection_pct=(100*agg["pulse_rejected"]/agg["pulse_samples"]
                                            if agg["pulse_samples"] else np.nan)))
    return rows

def _aggregate_injections(rows):
    if not rows:
        return []
    df = pd.DataFrame(rows)
    keys = ["participant", "eye", "shape", "amplitude_mm", "duration_s", "sign"]
    counts = ["eligible_events", "detected_events", "center_lost", "affected_samples",
              "affected_rejected", "neighbor_samples", "neighbor_rejected"]
    grouped = df.groupby(keys, as_index=False).agg(
        recordings=("recording", "nunique"),
        **{name: (name, "sum") for name in counts})
    grouped["detection_pct"] = 100*grouped.detected_events/grouped.eligible_events.replace(0, np.nan)
    grouped["center_lost_pct"] = 100*grouped.center_lost/grouped.eligible_events.replace(0, np.nan)
    grouped["affected_rejected_pct"] = 100*grouped.affected_rejected/grouped.affected_samples.replace(0, np.nan)
    grouped["neighbor_lost_pct"] = 100*grouped.neighbor_rejected/grouped.neighbor_samples.replace(0, np.nan)
    return grouped.to_dict("records")


def _aggregate_noise(rows):
    if not rows:
        return []
    df = pd.DataFrame(rows)
    keys = ["participant", "eye", "perturbation", "level", "level_unit", "replicate"]
    counts = ["original_valid_samples", "available_samples", "missing_samples",
              "score_eligible_samples", "curvature_rejected_samples", "retained_samples"]
    grouped = df.groupby(keys, as_index=False)[counts].sum()
    grouped["score_eligible_pct"] = 100*grouped.score_eligible_samples/grouped.available_samples.replace(0, np.nan)
    grouped["curvature_rejection_pct"] = (
        100*grouped.curvature_rejected_samples/grouped.score_eligible_samples.replace(0, np.nan))
    grouped["retained_of_original_valid_pct"] = (
        100*grouped.retained_samples/grouped.original_valid_samples.replace(0, np.nan))
    grouped["missing_of_original_valid_pct"] = (
        100*grouped.missing_samples/grouped.original_valid_samples.replace(0, np.nan))
    return grouped.to_dict("records")


def _participant_seed(seed, participant):
    return (int(seed)+zlib.crc32(participant.encode("utf-8"))) % (2**32)


def load_curvature_recording(path):
    """Retry PyEDFlib's cannot-open error on the HABS data mount."""
    for delay in (1, 3, 8):
        try:
            return load_pupil_recording(path)
        except OSError as exc:
            if exc.errno != 123:
                raise
            print(f"Retrying oculometry read in {delay}s: {path.name}", flush=True)
            sleep(delay)
    return load_pupil_recording(path)


def analyze_participant(participant, paths, config, replicates, seed):
    threshold_out, injection_out, neighborhood_out = [], [], []
    noise_out, sampling_out, score_chunks = [], [], []
    for path in paths:
        try:
            rec = load_curvature_recording(path)
        except MissingOculometryError:
            continue
        t = rec.samples.time_s.to_numpy(dtype=float)
        for eye_index, eye in enumerate(("left", "right")):
            x = rec.samples[f"pupildiameter_{eye}"].to_numpy(dtype=float)
            base_invalid, valid, score = _base_signal(t, x, config)
            finite_scores = score[np.isfinite(score) & valid]
            if len(finite_scores):
                score_chunks.append(finite_scores)
            threshold_out.extend(threshold_rows(rec, eye, t, x, base_invalid, valid, score, config))
            injection_out.extend(artifact_sensitivity_rows(rec, eye, t, x, valid, score, config))
            neighborhood_out.extend(neighborhood_rows(rec, eye, t, x, base_invalid, valid, config))
            local_seed = _participant_seed(seed+eye_index, path.stem)
            noise_out.extend(noise_missingness_rows(rec, eye, t, x, valid, config,
                                                    replicates=replicates, seed=local_seed))
            sampling_out.extend(sampling_rate_rows(rec, eye, t, x, valid, config))
    scores = np.concatenate(score_chunks) if score_chunks else np.array([], dtype=float)
    participant_threshold = float(np.quantile(scores, .977)) if len(scores) else np.nan
    return dict(participant=participant, participant_threshold_mm=participant_threshold,
                threshold_score_samples=int(len(scores)), threshold=threshold_out,
                injections=_aggregate_injections(injection_out),
                neighborhood=neighborhood_out, noise=_aggregate_noise(noise_out),
                sampling=sampling_out)


def _participant_threshold_metrics(paths, strategies, config):
    """Load each recording once while evaluating several frozen thresholds."""
    sums = {name: dict(observed=0, retained=0, jumps=0, covered=0, residual=0, exposure=0.)
            for name, _ in strategies}
    for path in paths:
        try:
            rec = load_curvature_recording(path)
        except MissingOculometryError:
            continue
        t = rec.samples.time_s.to_numpy(dtype=float)
        for eye in ("left", "right"):
            x = rec.samples[f"pupildiameter_{eye}"].to_numpy(dtype=float)
            base_invalid, valid, score = _base_signal(t, x, config)
            for name, threshold in strategies:
                metric = _quality(t, x, base_invalid, score, threshold, config)
                total = sums[name]
                total["observed"] += metric["observed_samples"]
                total["retained"] += metric["retained_samples"]
                total["jumps"] += metric["raw_jump_episodes"]
                total["covered"] += metric["covered_jump_episodes"]
                if np.isfinite(metric["residual_discontinuities"]):
                    total["residual"] += metric["residual_discontinuities"]
                if np.isfinite(metric["valid_pair_exposure_s"]):
                    total["exposure"] += metric["valid_pair_exposure_s"]
    rows = []
    for name, threshold in strategies:
        total = sums[name]
        rows.append(dict(
            threshold_strategy=name, threshold_mm=threshold,
            observed_samples=total["observed"], retained_samples=total["retained"],
            retained_pct=(100*total["retained"]/total["observed"] if total["observed"] else np.nan),
            raw_jump_episodes=total["jumps"], covered_jump_episodes=total["covered"],
            jump_coverage_pct=(100*total["covered"]/total["jumps"] if total["jumps"] else np.nan),
            residual_jumps_per_min=(60*total["residual"]/total["exposure"]
                                    if total["exposure"] else np.nan)))
    return rows

def split_participants(participants, seed=42, development_fraction=.70):
    participants = sorted(set(participants))
    if len(participants) < 2:
        return set(participants), set()
    rng = np.random.default_rng(seed)
    shuffled = np.array(participants, dtype=object)
    rng.shuffle(shuffled)
    n_dev = min(len(participants)-1, max(1, int(round(development_fraction*len(participants)))))
    return set(shuffled[:n_dev].tolist()), set(shuffled[n_dev:].tolist())


def threshold_generalization(paths_by_participant, participant_thresholds, seed, config):
    participants = sorted(paths_by_participant)
    development, held_out = split_participants(participants, seed)
    dev_values = [participant_thresholds[p] for p in development
                  if np.isfinite(participant_thresholds[p])]
    global_threshold = float(np.median(dev_values)) if dev_values else np.nan
    calibration = []
    for participant in participants:
        calibration.append(dict(
            participant=participant,
            split=("development" if participant in development else "held_out"),
            target_score_retention_pct=97.7,
            participant_quantile_threshold_mm=participant_thresholds[participant],
            threshold_score_samples=participant_thresholds[participant+"_n"],
            development_global_threshold_mm=global_threshold))
    rows = []
    for participant in sorted(held_out):
        strategies = [("fixed_0.293mm", CURVATURE_THRESHOLD_MM)]
        if np.isfinite(global_threshold):
            strategies.append(("development_global", global_threshold))
        if np.isfinite(participant_thresholds[participant]):
            strategies.append(("participant_specific_unsupervised",
                               participant_thresholds[participant]))
        for metrics in _participant_threshold_metrics(
                paths_by_participant[participant], strategies, config):
            rows.append(dict(participant=participant, **metrics))
    return calibration, rows, global_threshold


def _participant_fixed_threshold_rows(rows):
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame()
    df = df[np.isclose(df.threshold_mm, CURVATURE_THRESHOLD_MM)]
    grouped = df.groupby("participant", as_index=False)[[
        "observed_samples", "retained_samples", "raw_jump_episodes",
        "covered_jump_episodes", "residual_discontinuities", "valid_pair_exposure_s"]].sum()
    grouped["retained_pct"] = 100*grouped.retained_samples/grouped.observed_samples.replace(0, np.nan)
    grouped["jump_coverage_pct"] = 100*grouped.covered_jump_episodes/grouped.raw_jump_episodes.replace(0, np.nan)
    grouped["residual_jumps_per_min"] = (
        60*grouped.residual_discontinuities/grouped.valid_pair_exposure_s.replace(0, np.nan))
    return grouped


def cohort_size_scaling(rows, repeats=200, seed=42):
    """Repeated participant subsampling; intervals describe subset-estimate stability."""
    people = _participant_fixed_threshold_rows(rows)
    if people.empty:
        return []
    n = len(people)
    sizes = sorted({k for k in (25, 50, 100, 150, 200, 250, 300, 350) if k <= n} | {n})
    rng = np.random.default_rng(seed)
    metrics = ("retained_pct", "jump_coverage_pct", "residual_jumps_per_min")
    values = {metric: people[metric].to_numpy(float) for metric in metrics}
    output = []
    for size in sizes:
        draws = {metric: [] for metric in metrics}
        for _ in range(repeats if size < n else 1):
            selected = rng.choice(n, size=size, replace=False)
            for metric in metrics:
                sample = values[metric][selected]
                draws[metric].append(float(np.nanmean(sample)) if np.isfinite(sample).any() else np.nan)
        row = dict(participants=size, repeats=len(draws[metrics[0]]))
        for metric in metrics:
            finite = np.asarray(draws[metric], dtype=float)
            finite = finite[np.isfinite(finite)]
            row[metric+"_mean"] = float(np.mean(finite)) if len(finite) else np.nan
            row[metric+"_subsample_lo95"] = float(np.quantile(finite, .025)) if len(finite) else np.nan
            row[metric+"_subsample_hi95"] = float(np.quantile(finite, .975)) if len(finite) else np.nan
            row[metric+"_subsample_width95"] = (
                row[metric+"_subsample_hi95"]-row[metric+"_subsample_lo95"]
                if len(finite) else np.nan)
        output.append(row)
    return output


def _write_report(out, metadata, global_threshold):
    lines = [
        "# Curvature ablation and scaling experiments", "",
        f"Participants: {metadata['participants']}; recordings: {metadata['recordings']}.",
        (f"Development-derived threshold (97.7% score quantile, participant-median): "
         f"{global_threshold:.4f} mm." if np.isfinite(global_threshold)
         else "Development-derived threshold unavailable (insufficient participants)."),
        "", "## Experiments and outputs", "",
        "1. Threshold sensitivity: curvature cutoffs from 0.05 to 0.80 mm.",
        "2. Sampling-rate robustness: anti-aliased resampling to 50–150 Hz; fixed",
        "   versus dt-squared threshold scaling. This scaling is approximate for",
        "   smooth curvature and is not expected to preserve impulse response.",
        "3. Artifact amplitude/duration: positive/negative impulse, step, ramp and",
        "   oscillation injections across 0.05–1.00 mm and 0.025–0.50 s.",
        "4. Neighborhood ablation: leave-one-out local linear prediction using",
        "   3/5/7/9 points, compared at 97/98/99% matched retention.",
        "5. Noise/missingness: Gaussian noise, random dropout and contiguous gaps.",
        "6. Participant threshold generalization: 70/30 participant split; the",
        "   global threshold is the median participant 97.7th score percentile",
        "   on development participants. Participant-specific test thresholds",
        "   are unsupervised within-person references, not held-out estimates.",
        "7. Cohort-size scaling: repeated participant subsamples; intervals show",
        "   subset-estimate stability, not independent external validation.", "",
        "## Interpretation limits", "",
        "Raw-speed jump coverage is a proxy, not labeled artifact sensitivity.",
        "Synthetic disturbances are controlled probes, not natural-artifact truth.",
        "No video timestamps or emotion labels are used. Sampling times are",
        "reconstructed from the BDF export. The production threshold remains",
        "0.293 mm; these experiments do not change it automatically.",
        "", "See the CSV files for recording-level numerators and denominators.", "",
    ]
    (out/"curvature_experiments.md").write_text("\n".join(lines), encoding="utf-8")


def run_curvature_experiments(data_dir, out_dir, *, participants=None,
                              include_pilot=False, max_recordings=None,
                              n_jobs=3, replicates=3, cohort_repeats=200, seed=42):
    data_dir, out = Path(data_dir).resolve(), Path(out_dir).resolve()
    if data_dir == out or data_dir in out.parents:
        raise ValueError("Output directory must be outside the dataset")
    paths = discover_recordings(data_dir, "CURATED")
    if not include_pilot:
        paths = [p for p in paths if p.parent.name not in PILOT]
    if participants is not None:
        wanted = set(participants)
        paths = [p for p in paths if p.parent.name in wanted]
    if max_recordings is not None:
        if max_recordings < 1:
            raise ValueError("max_recordings must be positive")
        paths = paths[:max_recordings]
    if not paths:
        raise FileNotFoundError("No CURATED recordings in the selected cohort")
    if n_jobs < 1 or replicates < 1 or cohort_repeats < 1:
        raise ValueError("n_jobs, replicates and cohort_repeats must be positive")
    paths_by_participant = defaultdict(list)
    for path in paths:
        paths_by_participant[path.parent.name].append(path)
    config = PupilConfig()
    with parallel_config(backend="loky", inner_max_num_threads=1):
        results = Parallel(n_jobs=n_jobs)(
            delayed(analyze_participant)(participant, sorted(person_paths), config,
                                         replicates, seed)
            for participant, person_paths in sorted(paths_by_participant.items()))
    threshold_rows = [row for result in results for row in result["threshold"]]
    injection_rows = [row for result in results for row in result["injections"]]
    neighborhood = [row for result in results for row in result["neighborhood"]]
    noise = [row for result in results for row in result["noise"]]
    sampling = [row for result in results for row in result["sampling"]]
    participant_thresholds = {r["participant"]: r["participant_threshold_mm"] for r in results}
    score_counts = {r["participant"]: r["threshold_score_samples"] for r in results}
    for participant, count in score_counts.items():
        participant_thresholds[participant+"_n"] = count
    calibration, generalization, global_threshold = threshold_generalization(
        paths_by_participant, participant_thresholds, seed, config)
    scaling = cohort_size_scaling(threshold_rows, repeats=cohort_repeats, seed=seed)
    out.mkdir(parents=True, exist_ok=True)
    outputs = {
        "curvature_threshold_sensitivity.csv": threshold_rows,
        "curvature_amplitude_duration.csv": injection_rows,
        "curvature_neighborhood_ablation.csv": neighborhood,
        "curvature_noise_missingness.csv": noise,
        "curvature_sampling_rate.csv": sampling,
        "curvature_threshold_calibration.csv": calibration,
        "curvature_threshold_generalization.csv": generalization,
        "curvature_cohort_scaling.csv": scaling,
    }
    for filename, rows in outputs.items():
        pd.DataFrame(rows).to_csv(out/filename, index=False)
    metadata = dict(
        participants=len(paths_by_participant), recordings=len(paths),
        excluded_pilot=not include_pilot, pilot_ids=sorted(PILOT),
        production_threshold_mm=CURVATURE_THRESHOLD_MM,
        development_global_threshold_mm=(global_threshold if np.isfinite(global_threshold) else None),
        threshold_grid_mm=list(THRESHOLDS_MM), target_rates_hz=list(TARGET_RATES_HZ),
        amplitude_grid_mm=list(AMPLITUDES_MM), duration_grid_s=list(DURATIONS_S),
        neighborhood_points=list(WINDOW_POINTS), noise_replicates=replicates,
        cohort_subsample_repeats=cohort_repeats, seed=seed,
        timestamp_source="uniform estimate from BDF export metadata",
        video_alignment_used=False)
    (out/"curvature_experiment_metadata.json").write_text(json.dumps(metadata, indent=2))
    _write_report(out, metadata, global_threshold)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--participant", action="append", dest="participants")
    parser.add_argument("--include-pilot", action="store_true")
    parser.add_argument("--max-recordings", type=int)
    parser.add_argument("--n-jobs", type=int, default=3)
    parser.add_argument("--replicates", type=int, default=3)
    parser.add_argument("--cohort-repeats", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    result = run_curvature_experiments(**vars(args))
    print(f"Curvature experiments processed {result['participants']} participants "
          f"and {result['recordings']} recordings.")


if __name__ == "__main__":
    main()
