"""Historical threshold sensitivity, generalization and cohort-size scaling."""
import numpy as np
import pandas as pd
from src.experiments.ablation.common import (
    CURVATURE_THRESHOLD_MM, THRESHOLDS_MM, _base_signal, _quality, load_curvature_recording,
    split_participants,
)
from src.pupillometry.loader import MissingOculometryError


def threshold_rows(rec, eye, t, x, base_invalid, score, config):
    return [dict(participant=rec.participant, recording=rec.path.stem,
                 task=rec.task, eye=eye,
                 **_quality(t, x, base_invalid, score, threshold, config))
            for threshold in THRESHOLDS_MM]


def _participant_threshold_metrics(paths, strategies, config):
    """Load each recording once while evaluating several frozen thresholds."""
    counts = ["observed_samples", "retained_samples", "raw_jump_episodes",
              "covered_jump_episodes", "residual_discontinuities", "valid_pair_exposure_s"]
    rows = []
    for path in paths:
        try:
            rec = load_curvature_recording(path)
        except MissingOculometryError:
            continue
        t = rec.samples.time_s.to_numpy(float)
        for eye in ("left", "right"):
            x = rec.samples[f"pupildiameter_{eye}"].to_numpy(float)
            base, _, score = _base_signal(t, x, config)
            for name, threshold in strategies:
                rows.append(dict(threshold_strategy=name,
                                 **_quality(t, x, base, score, threshold, config)))
    totals = pd.DataFrame(rows, columns=["threshold_strategy", *counts]).groupby("threshold_strategy")[counts].sum()
    totals = totals.reindex([name for name, _ in strategies], fill_value=0)
    return [dict(threshold_strategy=name, threshold_mm=threshold,
                 observed_samples=int(r.observed_samples), retained_samples=int(r.retained_samples),
                 retained_pct=100*r.retained_samples/r.observed_samples if r.observed_samples else np.nan,
                 raw_jump_episodes=int(r.raw_jump_episodes), covered_jump_episodes=int(r.covered_jump_episodes),
                 jump_coverage_pct=100*r.covered_jump_episodes/r.raw_jump_episodes if r.raw_jump_episodes else np.nan,
                 residual_jumps_per_min=60*r.residual_discontinuities/r.valid_pair_exposure_s if r.valid_pair_exposure_s else np.nan)
            for (name, threshold), r in zip(strategies, totals.itertuples(), strict=True)]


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
    values = people[list(metrics)]
    output = []
    for size in sizes:
        draws = pd.DataFrame([values.iloc[rng.choice(n, size=size, replace=False)].mean()
                              for _ in range(repeats if size < n else 1)])
        limits = draws.quantile([.025, .975])
        row = dict(participants=size, repeats=len(draws))
        for metric in metrics:
            lo, hi = limits[metric]
            row.update({metric+"_mean": draws[metric].mean(),
                        metric+"_subsample_lo95": lo, metric+"_subsample_hi95": hi,
                        metric+"_subsample_width95": hi-lo})
        output.append(row)
    return output
