"""Historical artifact morphology and matched-retention neighborhood ablations."""
import numpy as np
import pandas as pd
from src.evaluation.metrics import discontinuities, jump_coverage
from src.experiments.ablation.common import (
    AMPLITUDES_MM, CURVATURE_THRESHOLD_MM, DURATIONS_S, TARGET_RETENTION, WINDOW_POINTS, _score_at,
    _select_sites, artifact_wave, event_counts,
)
from src.pupillometry.curvature import local_linear_loo_score, speed, speed_threshold


def artifact_sensitivity_rows(rec, eye, t, x, valid, score, max_sites=4):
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
    before = score > CURVATURE_THRESHOLD_MM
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
                altered[lo:hi] += sign*amplitude*artifact_wave(shape, hi-lo)
                event_specs.append((center, lo, hi))
            impacted = sorted({i for _, lo, hi in event_specs
                               for i in range(max(1, lo-flank), min(len(x)-1, hi+flank))})
            changed = _score_at(t, altered, valid, impacted)
            original = score[impacted]
            newly = np.isfinite(changed) & (changed > CURVATURE_THRESHOLD_MM)
            newly &= ~(np.isfinite(original) & (original > CURVATURE_THRESHOLD_MM))
            flags = np.zeros(len(x), dtype=bool)
            flags[impacted] = newly
            c = event_counts(event_specs, flags, before,
                             flank, first=1, stop=len(x)-1)
            events, detected, center_lost = (int(c[k]) for k in ("events", "detected", "center_new"))
            affected, affected_rejected, neighbor_samples, neighbor_rejected = (
                int(c[k]) for k in ("affected", "affected_new", "neighbors", "neighbor_new"))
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
    for name, num, den in (
        ("detection_pct", "detected_events", "eligible_events"),
        ("center_lost_pct", "center_lost", "eligible_events"),
        ("affected_rejected_pct", "affected_rejected", "affected_samples"),
        ("neighbor_lost_pct", "neighbor_rejected", "neighbor_samples"),
    ):
        grouped[name] = 100*grouped[num]/grouped[den].replace(0, np.nan)
    return grouped.to_dict("records")
