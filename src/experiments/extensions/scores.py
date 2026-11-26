"""Rankable adaptations of the declared masking baselines."""
from dataclasses import replace

import numpy as np
from src.pupillometry.baselines.binocular import binocular_disagreement_scores
from src.pupillometry.baselines.trend import kret_rejection_mask, robust_loess_trend
from src.pupillometry.curvature import curvature_error, local_linear_loo_score, moving_average_error, peak_speed
from src.pupillometry.masking import artefact_mask

CLEAR = "curvature5"
STENCILS = ("curvature3", CLEAR, "curvature7", "curvature9")
METHODS = ("speed_mad", "size_zscore", "curvature3", "binocular", "loess",
           "kret_ranked", "moving_average", CLEAR)
KRET_SCALES = (.25, .5, 1., 2., 4., 8., 16.)


def kret_rank(t, x, base, config):
    """Ordinal severity: largest tested threshold scale rejecting a sample.

    Full multistage masks are not necessarily nested. The grid defines a new
    ranked adaptation, not a continuous threshold or exact published Kret
    algorithm. Gap/island settings stay fixed; never-rejected samples score 0.
    """
    rank = np.zeros(len(x))
    for scale in KRET_SCALES:
        cfg = replace(config, rejection_speed_mads=config.rejection_speed_mads*scale,
                      kret_trend_mads=config.kret_trend_mads*scale,
                      kret_trend_floor_mm=config.kret_trend_floor_mm*scale)
        rank[kret_rejection_mask(t, x, base, cfg)] = scale
    return rank


def scores_for_pair(t, eyes, config, *, rank_baselines=True):
    base = [artefact_mask(t, x, config) for x in eyes]
    binocular = (binocular_disagreement_scores(t, *eyes, *base, config)[0]
                 if rank_baselines else (None,None))
    result = []
    for x, invalid, disparity in zip(eyes, base, binocular, strict=True):
        valid = ~invalid & np.isfinite(x)
        y = np.where(valid, x, np.nan)
        scores = {"curvature3":curvature_error(t,y),
                  **{f"curvature{k}":local_linear_loo_score(t,y,window_points=k) for k in (5,7,9)}}
        if rank_baselines:
            mean = x[valid].mean() if valid.any() else np.nan
            scores.update(speed_mad=peak_speed(t,y), size_zscore=np.abs(y-mean),
                          binocular=disparity, loess=np.abs(y-robust_loess_trend(t,x,valid,config.loess_span_s)),
                          kret_ranked=kret_rank(t,x,invalid,config),
                          moving_average=moving_average_error(t,y))
        result.append((invalid,{k:np.where(valid,v,np.nan) for k,v in scores.items()}))
    return result


def rank_indices(score, common, tie_order):
    """One independent deterministic tie permutation shared across methods."""
    ids = tie_order[common[tie_order]]
    return ids[np.argsort(-score[ids],kind="stable")]


def matched_mask(base, observed, ranking, target):
    n = int(observed.sum())
    keep = round(n*target/100)
    budget = int((observed&~base).sum())-keep
    if not n or not 0 <= budget <= len(ranking):
        return None
    result = base.copy()
    result[ranking[:budget]] = True
    if (observed&~result).sum() != keep:
        raise AssertionError("Matched budget failed")
    return result
