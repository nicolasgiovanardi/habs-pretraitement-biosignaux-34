"""Compare original pupil measurements with artefact masking."""

import numpy as np
import pandas as pd
from ..config import BATCH_PIPELINES, EYES, PupilConfig
from .masking import artefact_mask
from .binocular import differential_innovation_masks
from .competitors import (loess_mask, kret_rejection_mask,
                          binocular_disagreement_masks)
from .robust import curvature_error, dilation_speed_outliers


def clean_eye(t, x, pipeline, config):
    if pipeline in ("mask_binocular_innovation", "mask_binocular_disagreement"):
        raise ValueError("Binocular mask requires both eyes; use clean_pupil")
    if pipeline not in BATCH_PIPELINES:
        raise ValueError(f"Unknown pipeline: {pipeline}")
    dt = np.diff(t)
    if len(x) < 2 or len(t) != len(x) or not np.isfinite(t).all() or np.any(dt <= 0):
        raise ValueError("Need matching samples and finite, strictly increasing times")
    invalid = artefact_mask(t, x, config)
    if pipeline == "mask_speed_mad":
        invalid |= dilation_speed_outliers(t, x, invalid, config.rejection_speed_mads)
    elif pipeline == "mask_curvature":
        invalid |= curvature_error(t, np.where(invalid, np.nan, x)) > config.curvature_cutoff_mm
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


def clean_pupil(frame, pipeline, config=PupilConfig(), *, algorithm=None):
    """Dispatch baseline cleaning or an explicitly fitted full-frame transformer.

    Custom algorithms receive every input column, including gaze/geometry.
    Their transform() returns time_s, both diameters, and per-eye flagged and
    interpolated masks. Fit on permitted calibration/training data upstream.
    """
    if algorithm is not None:
        if pipeline in BATCH_PIPELINES:
            raise ValueError("Custom algorithm needs its own pipeline name")
        output = algorithm.transform(frame.copy())
        if not isinstance(output, pd.DataFrame) or not output.index.equals(frame.index):
            raise ValueError("Algorithm output must preserve the input DataFrame index")
        if not output.time_s.equals(frame.time_s):
            raise ValueError("Algorithm output must preserve input timestamps")
        for eye in EYES:
            for suffix in ("flagged", "interpolated"):
                mask = output[f"{eye}_{suffix}"]
                if not pd.api.types.is_bool_dtype(mask.dtype) or mask.isna().any():
                    raise ValueError("Algorithm provenance masks must be nonmissing booleans")
        result = frame.copy()
        for eye in EYES:
            for name in (f"pupildiameter_{eye}", f"{eye}_flagged", f"{eye}_interpolated"):
                result[name] = output[name]
        result["pupil_mean_mm"] = result[[f"pupildiameter_{eye}" for eye in EYES]].mean(axis=1)
        return result
    result = frame.copy()
    if pipeline in ("mask_binocular_innovation", "mask_binocular_disagreement"):
        t = frame.time_s.to_numpy(dtype=float)
        original = [frame[f"pupildiameter_{eye}"].to_numpy(dtype=float) for eye in EYES]
        baseline = [clean_eye(t, x, "mask_only", config) for x in original]
        if pipeline == "mask_binocular_innovation":
            extra = differential_innovation_masks(
                t, original[0], original[1], baseline[0][1], baseline[1][1], config)
        else:
            extra = binocular_disagreement_masks(
                t, original[0], original[1], baseline[0][1], baseline[1][1], config)
        for i, eye in enumerate(EYES):
            name = f"pupildiameter_{eye}"
            invalid = baseline[i][1] | extra[i]
            y = original[i].copy()
            y[invalid] = np.nan
            result[name] = y
            result[f"{eye}_flagged"] = invalid
            result[f"{eye}_interpolated"] = np.zeros(len(y), dtype=bool)
    else:
        for eye in EYES:
            name = f"pupildiameter_{eye}"
            x = frame[name].to_numpy(dtype=float)
            y, invalid, filled = clean_eye(result.time_s.to_numpy(), x, pipeline, config)
            result[name] = y
            result[f"{eye}_flagged"] = invalid
            result[f"{eye}_interpolated"] = filled
    result["pupil_mean_mm"] = result[[f"pupildiameter_{eye}" for eye in EYES]].mean(axis=1)
    return result
