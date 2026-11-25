"""Matched-retention budgets and controlled perturbation validation."""
import numpy as np
import argparse
import zlib
import pandas as pd
from src.evaluation.metrics import jump_coverage, quality_summary
from src.pupillometry.curvature import curvature_error, peak_speed, speed, speed_threshold
from src.pupillometry.clear import clean_eye, clean_pupil
from pathlib import Path
from joblib import Parallel, delayed, parallel_config
from src.pupillometry.config import BATCH_PIPELINES, EYES, PupilConfig
from src.pupillometry.loader import (
    discover_recordings,
    load_pupil_recording,
    MissingOculometryError,
)


SCOPES = ("common_triples", "all_valid")


def compare_budgets(t, x, base, config, rng):
    observed = np.isfinite(x)
    valid = ~base & observed
    y = np.where(valid, x, np.nan)
    curvature = curvature_error(t, y)
    mean = y[valid].mean() if valid.any() else np.nan
    scores = {
        "curvature": curvature,
        "speed": peak_speed(t, y),
        "size": np.abs(y - mean),
    }
    # Draw tie ordering once so comparisons and scopes use consistent tie breaks.
    tie_order = rng.permutation(np.flatnonzero(valid))
    limit = speed_threshold(speed(t, x), config.speed_mad_multiplier)
    rows = []
    for scope in SCOPES:
        if scope == "common_triples":
            allowed = np.isfinite(curvature)
        else:
            allowed = valid
        candidates = tie_order[allowed[tie_order]]
        rankable = {name: int(np.isfinite(score[candidates]).sum())
                    for name, score in scores.items()}
        for target in (97, 98, 99):
            keep = round(int(observed.sum()) * target / 100)
            k = int(valid.sum()) - keep
            # Pairwise comparison requires all compared methods to attain the budget.
            feasible = bool(observed.any() and 0 <= k <= min(rankable.values()))
            for name, score in scores.items():
                finite = candidates[np.isfinite(score[candidates])]
                ranked = finite[np.argsort(-score[finite], kind="stable")]
                row = dict(
                    scope=scope, method=name, target=target,
                    observed=int(observed.sum()), baseline_retained=int(valid.sum()),
                    candidate_count=len(candidates), rankable_count=rankable[name],
                    feasible=feasible,
                )
                if feasible:
                    removed = base.copy()
                    removed[ranked[:k]] = True
                    actual_retained = int((observed & ~removed).sum())
                    if actual_retained != keep:
                        raise AssertionError("Matched retention count changed")
                    count, covered, pct = jump_coverage(t, x, limit, removed)
                    row.update(retained=actual_retained,
                               raw_jump_episodes=count,
                               covered_jump_episodes=covered,
                               jump_episode_coverage_pct=pct)
                rows.append(row)
    return rows


def injection_rows(t, x, original_masks, config, rng):
    dt = float(np.median(np.diff(t)))
    radius = max(3, round(0.5 / dt))
    margin = max(1, round(0.1 / dt))
    pad = radius + margin
    jointly_accepted = ~np.logical_or.reduce(list(original_masks.values()))
    candidates = np.arange(pad, len(x) - 2 * pad, 4 * pad)
    candidates += rng.integers(0, pad, size=len(candidates))

    groups = {"clean": [], "challenging": []}
    for c in candidates:
        # The injected region itself must be valid and initially accepted.
        if not jointly_accepted[c-radius:c+radius+1].all():
            continue
        context = jointly_accepted[c-pad:c+pad+1]
        if context.all():
            groups["clean"].append(int(c))
        elif np.isfinite(x[c-pad:c+pad+1]).all():
            groups["challenging"].append(int(c))
    # Bound computational cost; the same sites are used across perturbations.
    for label, cap in (("clean", 16), ("challenging", 8)):
        rng.shuffle(groups[label])
        groups[label] = groups[label][:cap]

    rows = []
    for context, centres in groups.items():
        if not centres:
            continue
        for kind in ("spike", "step", "step_long", "dilation"):
            altered = x.copy()
            spans = []
            for i, c in enumerate(centres):
                amplitude = (0.5, 1.0)[i % 2]
                if kind == "dilation":
                    lo, hi = c-radius, c+radius+1
                    altered[lo:hi] += amplitude * np.hanning(2*radius+1)
                else:
                    width = (1 if kind == "spike" else
                             max(3, round((1.0 if kind == "step_long" else 0.1) / dt)))
                    lo, hi = c-width//2, c-width//2+width
                    altered[lo:hi] += (-1 if (i//2)%2 else 1) * amplitude
                spans.append((lo, hi, c))
            for method, before in original_masks.items():
                _, removed, _ = clean_eye(t, altered, method, config)
                newly_removed = removed & ~before
                rows.append(dict(
                    context=context, method=method, kind=kind, events=len(spans),
                    detected=sum(removed[l:h].any() for l, h, c in spans),
                    newly_detected=sum(newly_removed[l:h].any() for l, h, c in spans),
                    centre_lost=sum(removed[c] for l, h, c in spans),
                    newly_centre_lost=sum(newly_removed[c] for l, h, c in spans),
                    affected_samples=sum(h-l for l, h, c in spans),
                    affected_rejected=sum(removed[l:h].sum() for l, h, c in spans),
                    newly_affected_rejected=sum(newly_removed[l:h].sum() for l, h, c in spans),
                    neighbour_samples=2*margin*len(spans),
                    neighbour_lost=sum(removed[l-margin:l].sum()+removed[h:h+margin].sum()
                                       for l, h, c in spans),
                    newly_neighbour_lost=sum(newly_removed[l-margin:l].sum() +
                                            newly_removed[h:h+margin].sum()
                                            for l, h, c in spans),
                ))
    return rows


PILOT = {"P001", "P002", "P004", "P047"}
METHODS = ("mask_only", "mask_curvature", "mask_speed_mad", "mask_size_zscore")


def evaluate(path, max_rate_discrepancy_pct=None):
    try:
        rec = load_pupil_recording(path)
    except MissingOculometryError:
        return [], [], [path.stem], [], []
    discrepancy = abs(rec.info["rate_discrepancy_percent"])
    if max_rate_discrepancy_pct is not None and discrepancy > max_rate_discrepancy_pct:
        raise ValueError(
            f"{path}: estimated timestamp grid differs from effective rate "
            f"by {discrepancy:.3f}% (allowed {max_rate_discrepancy_pct}%)")
    config = PupilConfig()
    budgets, injections = [], []
    for eye in EYES:
        t = rec.samples.time_s.to_numpy()
        x = rec.samples[f"pupildiameter_{eye}"].to_numpy()
        rng = np.random.default_rng(zlib.crc32(f"42:{path.stem}:{eye}".encode()))
        masks = {m: clean_eye(t, x, m, config)[1] for m in METHODS}
        key = dict(participant=rec.participant, recording=path.stem, eye=eye)
        for row in compare_budgets(t, x, masks["mask_only"], config, rng):
            budgets.append(dict(**key, **row))
        for row in injection_rows(t, x, masks, config, rng):
            injections.append(dict(**key, **row))
    # Same held-out recording, identical quality diagnostics for every pipeline.
    competitor_quality = []
    for method in BATCH_PIPELINES:
        cleaned = clean_pupil(rec.samples, method, config)
        competitor_quality.extend(quality_summary(rec, cleaned, method, config))
    timing = {"participant": rec.participant, "recording": path.stem,
              "timestamp_source": rec.info["timestamp_source"],
              "effective_rate_hz": rec.info["effective_rate_hz"],
              "reconstructed_rate_hz": rec.info["reconstructed_rate_hz"],
              "rate_discrepancy_percent": rec.info["rate_discrepancy_percent"],
              "timebase_grid_drift_s": rec.info["timebase_grid_drift_s"]}
    return budgets, injections, [], [timing], competitor_quality


def run(data_dir, out_dir, *, pilot=False, n_jobs=12, max_rate_discrepancy_pct=None):
    if max_rate_discrepancy_pct is not None and (
            not np.isfinite(max_rate_discrepancy_pct) or max_rate_discrepancy_pct < 0):
        raise ValueError("Timebase discrepancy tolerance must be finite and nonnegative")
    paths = [p for p in discover_recordings(Path(data_dir), "CURATED")
             if (p.parent.name in PILOT) == pilot]
    if not paths:
        raise ValueError("No recordings for the selected cohort")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with parallel_config(backend="loky", inner_max_num_threads=1):
        results = Parallel(n_jobs=n_jobs)(
            delayed(evaluate)(p, max_rate_discrepancy_pct) for p in paths)
    budgets, injections, skips, timing, competitor_quality = (
        [row for block in group for row in block] for group in zip(*results))
    if not budgets:
        raise ValueError("No eye recordings in selected cohort")
    pd.DataFrame(budgets).to_csv(out / "budgets.csv", index=False)
    pd.DataFrame(injections).to_csv(out / "injections.csv", index=False)
    pd.Series(skips, name="missing_oculometry").to_csv(out / "skipped.csv", index=False)
    pd.DataFrame(timing).to_csv(out / "timing_audit.csv", index=False)
    pd.DataFrame(competitor_quality).to_csv(out / "competitor_quality.csv", index=False)
    print(f"Evaluated {len(paths)-len(skips)} recordings; {len(skips)} missing eye streams", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data_dir")
    parser.add_argument("out_dir")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--n-jobs", type=int, default=12)
    parser.add_argument("--max-rate-discrepancy-pct", type=float)
    run(**vars(parser.parse_args()))
