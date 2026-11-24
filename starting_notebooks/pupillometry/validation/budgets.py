"""Paired retention comparisons on both common triples and deployable valid samples.

All scores use identical candidate indices within a scope. Undefined scores are
never selected merely to satisfy a target: such pairs are marked infeasible.
"""
import numpy as np
from ..evaluation.artefact_reduction import jump_coverage
from ..processing.robust import curvature_error, moving_average_error, peak_speed, speed, speed_threshold

SCOPES = ("common_triples", "all_valid")


def compare_budgets(t, x, base, config, rng, *, bdi_score=None):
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
    scopes = SCOPES
    if bdi_score is not None:
        scores.update(bdi=bdi_score, moving_average=moving_average_error(t, y))
        scopes = ("attributed_peaks", "binocular_all_valid")
    for scope in scopes:
        if scope == "attributed_peaks":
            allowed = np.isfinite(bdi_score)
        elif scope == "common_triples":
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
