"""Prespecified one-factor changes to the fixed BDI mask."""
from dataclasses import replace
import numpy as np
from ..config import EYES
from ..evaluation.artefact_reduction import quality_summary
from ..evaluation.pillars import synthetic_pulse_rows
from ..processing.pipeline import clean_pupil

BDI = "mask_binocular_innovation"


def sensitivity_rows(rec, retained, config):
    settings = [
        ("full", config),
        ("no_local_peak", replace(config, binocular_local_peak=False)),
        ("no_dominance_margin", replace(config, binocular_dominance=False)),
        ("fixed_scale_floor", replace(config, binocular_adaptive_scale=False)),
    ]
    for field, values in (("binocular_sigma_multiplier", (3, 4, 8, 10)),
                          ("binocular_min_dominance_mm", (.01, .05)),
                          ("binocular_peak_ratio", (1.1, 1.5))):
        settings.extend((f"{field}={v}", replace(config, **{field: v})) for v in values)
    rows = []
    for variant, setting in settings:
        result = clean_pupil(rec.samples, BDI, setting)
        keep = {e: np.isfinite(result[f"pupildiameter_{e}"].to_numpy()) for e in EYES}
        masks = {"mask_only": retained["mask_only"], BDI: keep}
        quality = quality_summary(rec, result, BDI, setting)
        pulses = synthetic_pulse_rows(rec, masks, setting, methods=(BDI,))
        for q, p in zip(quality, pulses, strict=True):
            rows.append(dict(**q, variant=variant,
                             newly_rejected_pulse_samples=p["newly_rejected_pulse_samples"],
                             baseline_valid_pulse_samples=p["baseline_valid_pulse_samples"]))
    return rows


def clock_sensitivity(rec, retained, config):
    """Re-run BDI on the sidecar effective-rate grid, with identical diameters."""
    frame = rec.samples.copy()
    hz = rec.info["effective_rate_hz"]
    frame["time_s"] = frame.time_s.iloc[0] + np.arange(len(frame)) / hz
    alternate = clean_pupil(frame, BDI, config)
    rows = []
    for eye in EYES:
        original = retained[BDI][eye]
        observed = np.isfinite(frame[f"pupildiameter_{eye}"].to_numpy())
        keep = np.isfinite(alternate[f"pupildiameter_{eye}"].to_numpy())
        rows.append(dict(participant=rec.participant, recording=rec.path.stem, eye=eye,
                         effective_hz=hz, export_hz=rec.info["reconstructed_rate_hz"],
                         finite_samples=int(observed.sum()), changed_decisions=int((keep != original).sum()),
                         export_retained=int(original.sum()), effective_retained=int(keep.sum())))
    return rows
