"""Historical noise, missingness and sampling-rate experiments."""
import numpy as np
import pandas as pd
from fractions import Fraction
from src.experiments.ablation.common import (
    BLOCK_GAPS_S, CURVATURE_THRESHOLD_MM, MISSING_FRACTIONS, NOISE_FRACTIONS, TARGET_RATES_HZ, _score_at,
    resample_valid_runs,
)
from src.pupillometry.curvature import curvature_error
from src.pupillometry.masking import contiguous_runs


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


def noise_missingness_rows(rec, eye, t, x, valid, replicates=3, seed=42):
    rng = np.random.default_rng(seed)
    scale = float(np.std(x[valid])) if valid.any() else 0.
    rows = []
    candidates = np.flatnonzero(valid)
    runs = list(contiguous_runs(valid))
    dt = np.median(np.diff(t))
    grids = (("gaussian_noise", "fraction_of_baseline_sd", NOISE_FRACTIONS),
             ("random_missingness", "fraction_of_baseline_valid", MISSING_FRACTIONS),
             ("contiguous_gap", "seconds", BLOCK_GAPS_S))
    for kind, unit, levels in grids:
        for level in levels:
            for replicate in range(replicates):
                available, altered = valid.copy(), x
                if kind == "gaussian_noise" and valid.any() and level:
                    altered = x.copy()
                    altered[valid] += rng.normal(0., level*scale, valid.sum())
                elif kind == "random_missingness":
                    count = int(round(level*len(candidates)))
                    if count:
                        available[rng.choice(candidates, size=count, replace=False)] = False
                elif kind == "contiguous_gap":
                    width = max(1, int(round(level/dt)))
                    possible = [(a, b) for a, b in runs if b-a >= width]
                    if possible:
                        a, b = possible[int(rng.integers(0, len(possible)))]
                        start = int(rng.integers(a, b-width+1))
                        available[start:start+width] = False
                rows.append(dict(participant=rec.participant, recording=rec.path.stem, eye=eye,
                                 perturbation=kind, level=level, level_unit=unit, replicate=replicate,
                                 **_condition_metrics(t, valid, available, altered, CURVATURE_THRESHOLD_MM)))
    return rows


def sampling_rate_rows(rec, eye, t, x, valid):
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
        for start, y in resample_valid_runs(x, valid, ratio):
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
