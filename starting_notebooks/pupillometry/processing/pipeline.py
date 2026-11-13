"""Mask pupil artefacts, interpolate short gaps, and filter finite runs."""

import numpy as np
import pandas as pd
from ..config import EYES, PIPELINES, PupilConfig
from .filtering import lowpass
from .gaps import interpolate_short
from .masking import artefact_mask


def clean_eye(t, x, pipeline, config):
    if pipeline not in PIPELINES:
        raise ValueError(f"Unknown pipeline: {pipeline}")
    dt = np.diff(t)
    if len(x) < 2 or len(t) != len(x) or not np.isfinite(t).all() or np.any(dt <= 0):
        raise ValueError("Need matching samples and finite, strictly increasing times")
    invalid = artefact_mask(t, x, config)
    y = x.copy()
    filled = np.zeros(len(x), dtype=bool)
    if pipeline != "raw":
        y[invalid] = np.nan
    if pipeline in {"short_linear", "short_linear_lowpass"}:
        y, filled = interpolate_short(t, y, config.max_gap_s)
    if pipeline == "short_linear_lowpass":
        y = lowpass(t, y, config.lowpass_hz)
    return y, invalid, filled


def clean_pupil(frame, pipeline, config=PupilConfig()):
    """Return processed diameter and provenance masks; leave geometry unchanged."""
    result = pd.DataFrame({"time_s": frame.time_s.to_numpy()})
    for eye in EYES:
        name = f"pupildiameter_{eye}"
        x = frame[name].to_numpy(dtype=float)
        y, invalid, filled = clean_eye(result.time_s.to_numpy(), x, pipeline, config)
        result[name] = y
        result[f"{eye}_flagged"] = invalid
        result[f"{eye}_interpolated"] = filled
    result["pupil_mean_mm"] = result[[f"pupildiameter_{eye}" for eye in EYES]].mean(axis=1)
    return result
