"""Compare original pupil measurements with artefact masking."""

import numpy as np
from src.pupillometry.config import AVAILABLE_PIPELINES, CLEAR_METHOD, EYES, PupilConfig
from src.pupillometry.masking import artefact_mask
from src.pupillometry.baselines import loess_mask, kret_rejection_mask, binocular_disagreement_masks
from src.pupillometry.curvature import curvature_error, local_linear_loo_score, dilation_speed_outliers, moving_average_error, adaptive_curvature_threshold


def clean_eye(t, x, pipeline, config):
    if pipeline == "mask_binocular_disagreement":
        raise ValueError("Binocular mask requires both eyes; use clean_pupil")
    if pipeline not in AVAILABLE_PIPELINES:
        raise ValueError(f"Unknown pipeline: {pipeline}")
    dt = np.diff(t)
    if len(x) < 2 or len(t) != len(x) or not np.isfinite(t).all() or np.any(dt <= 0):
        raise ValueError("Need matching samples and finite, strictly increasing times")
    invalid = artefact_mask(t, x, config)
    if pipeline == "mask_speed_mad":
        invalid |= dilation_speed_outliers(t, x, invalid, config.rejection_speed_mads)
    elif pipeline == "mask_moving_average":
        error = moving_average_error(t, np.where(invalid, np.nan, x))
        scored = error[np.isfinite(error)]
        if scored.size:
            invalid |= error > 18 * np.median(scored)
    elif pipeline == "mask_curvature":
        invalid |= curvature_error(t, np.where(invalid, np.nan, x)) > config.curvature_cutoff_mm
    elif pipeline in ("mask_curvature_quantile", "mask_curvature_mad"):
        score = curvature_error(t, np.where(invalid, np.nan, x))
        cutoff, _ = adaptive_curvature_threshold(score, pipeline, config)
        invalid |= score > cutoff
    elif pipeline in ("mask_curvature5", "mask_curvature5_quantile", "mask_curvature5_mad"):
        score = local_linear_loo_score(t, np.where(invalid, np.nan, x))
        cutoff = (config.curvature_cutoff_mm if pipeline == "mask_curvature5"
                  else adaptive_curvature_threshold(score, pipeline, config)[0])
        invalid |= score > cutoff
    elif pipeline == "mask_loess":
        invalid |= loess_mask(t, x, invalid, config)
    elif pipeline == "mask_kret_filter":
        invalid |= kret_rejection_mask(t, x, invalid, config)
    elif pipeline == "mask_size_zscore" and (~invalid).any():
        # PupEyes size rejection defaults, applied per recording and eye.
        valid = x[~invalid]
        mean, sd = valid.mean(), valid.std()
        if sd > 0.1 * mean:
            invalid |= np.abs(x - mean) > 2.5 * sd
    y = x.copy()
    filled = np.zeros(len(x), dtype=bool)
    if pipeline != "raw":
        y[invalid] = np.nan
    return y, invalid, filled


def clean_pupil(frame, pipeline=CLEAR_METHOD, config=PupilConfig()):
    """Apply one declared method and report per-eye rejection flags."""
    if pipeline not in AVAILABLE_PIPELINES:
        raise ValueError(f"Unknown pipeline: {pipeline}")
    result = frame.copy()
    t = frame.time_s.to_numpy(dtype=float)
    original = [frame[f"pupildiameter_{eye}"].to_numpy(dtype=float) for eye in EYES]
    binocular = pipeline == "mask_binocular_disagreement"
    if binocular:
        base_masks = [clean_eye(t, x, "mask_only", config)[1] for x in original]
        extra_masks = binocular_disagreement_masks(t, *original, *base_masks, config)
    for i, eye in enumerate(EYES):
        if binocular:
            invalid = base_masks[i] | extra_masks[i]
            y = original[i].copy()
            y[invalid] = np.nan
            filled = np.zeros(len(y), dtype=bool)
        else:
            y, invalid, filled = clean_eye(t, original[i], pipeline, config)
        result[f"pupildiameter_{eye}"] = y
        result[f"{eye}_flagged"] = invalid
        result[f"{eye}_interpolated"] = filled
    result["pupil_mean_mm"] = result[[f"pupildiameter_{eye}" for eye in EYES]].mean(axis=1, skipna=False)
    return result
