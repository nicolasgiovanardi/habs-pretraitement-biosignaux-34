"""Rank on common finite triples. The size ranking drops the production SD gate."""
import numpy as np
from ..evaluation.artefact_reduction import jump_coverage
from ..processing.robust import curvature_error, peak_speed, speed, speed_threshold


def compare_budgets(t, x, base, config, rng):
    observed = np.isfinite(x)
    valid = ~base & observed
    y = np.where(valid, x, np.nan)
    curvature = curvature_error(t, y)
    eligible = rng.permutation(np.flatnonzero(np.isfinite(curvature)))
    mean = y[valid].mean() if valid.any() else np.nan
    scores = {"curvature": curvature, "speed": peak_speed(t, y), "size": np.abs(y - mean)}
    limit = speed_threshold(speed(t, x), config.speed_mad_multiplier)
    rows = []
    for method, score in scores.items():
        ranked = eligible[np.argsort(-score[eligible], kind="stable")]
        for target in (97, 98, 99):
            keep = round(observed.sum() * target / 100)
            k = int(valid.sum() - keep)
            row = dict(method=method, target=target, observed=observed.sum(),
                       feasible=bool(observed.any() and 0 <= k <= len(ranked)))
            if row["feasible"]:
                removed = base.copy()
                removed[ranked[:k]] = True
                row.update(retained=keep, **jump_coverage(t, x, limit, removed))
            rows.append(row)
    return rows
