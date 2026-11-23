"""Paired synthetic controls for detecting eye-specific rather than shared impulses.

These probes hold the initial blink/range mask fixed after injection so that
comparisons isolate the incremental rejection criteria. Do not interpret them
as physical artifact ground truth.
"""
import zlib
import numpy as np
from ..processing.binocular import differential_innovation_masks
from ..processing.competitors import binocular_disagreement_masks
from ..processing.robust import curvature_error
from ..processing.pipeline import clean_pupil


def _extra_masks(t, left, right, baseline_left, baseline_right, config, method):
    if method == "mask_binocular_innovation":
        return differential_innovation_masks(
            t, left, right, baseline_left, baseline_right, config)
    if method == "mask_binocular_disagreement":
        return binocular_disagreement_masks(
            t, left, right, baseline_left, baseline_right, config)
    if method == "mask_curvature":
        return (
            curvature_error(t, np.where(baseline_left, np.nan, left)) >
            config.curvature_cutoff_mm,
            curvature_error(t, np.where(baseline_right, np.nan, right)) >
            config.curvature_cutoff_mm,
        )
    raise ValueError(f"Unsupported binocular-probe method: {method}")


def probe_recording(rec, config, max_sites=16):
    t = rec.samples.time_s.to_numpy(dtype=float)
    left = rec.samples.pupildiameter_left.to_numpy(dtype=float)
    right = rec.samples.pupildiameter_right.to_numpy(dtype=float)
    baseline = clean_pupil(rec.samples, "mask_only", config)
    invalid_left = baseline.left_flagged.to_numpy(dtype=bool)
    invalid_right = baseline.right_flagged.to_numpy(dtype=bool)
    base_good = ~(invalid_left | invalid_right)
    dt = np.median(np.diff(t))
    pad = max(4, round(0.6 / dt))
    if len(t) < 4*pad + 3:
        return []
    rng = np.random.default_rng(
        zlib.crc32(f"binocular:42:{rec.path.stem}".encode()))
    candidates = np.arange(pad, len(t) - 2*pad, 4*pad)
    candidates += rng.integers(0, pad, size=len(candidates))
    centres = [int(i) for i in candidates if base_good[i-pad:i+pad+1].all()]
    rng.shuffle(centres)
    centres = centres[:max_sites]
    if not centres:
        return []
    methods = ("mask_curvature", "mask_binocular_innovation",
               "mask_binocular_disagreement")
    originals = {
        method: _extra_masks(t, left, right, invalid_left, invalid_right, config, method)
        for method in methods
    }
    rows = []
    for scenario in ("left_spike", "right_spike", "shared_spike", "shared_smooth"):
        l, r = left.copy(), right.copy()
        for i, c in enumerate(centres):
            amplitude = (0.6, -0.6)[i % 2]
            if scenario == "shared_smooth":
                wave = amplitude * np.hanning(2*pad+1)
                l[c-pad:c+pad+1] += wave
                r[c-pad:c+pad+1] += wave
            else:
                if scenario in ("left_spike", "shared_spike"):
                    l[c] += amplitude
                if scenario in ("right_spike", "shared_spike"):
                    r[c] += amplitude
        for method in methods:
            masks = _extra_masks(t, l, r, invalid_left, invalid_right, config, method)
            new_left = masks[0] & ~originals[method][0]
            new_right = masks[1] & ~originals[method][1]
            a, b = new_left[centres], new_right[centres]
            rows.append({
                "participant": rec.participant,
                "recording": rec.path.stem,
                "scenario": scenario, "method": method,
                "injection_sites": len(centres),
                "newly_left_rejected": int(a.sum()),
                "newly_right_rejected": int(b.sum()),
                "newly_both_rejected": int((a & b).sum()),
                "newly_either_rejected": int((a | b).sum()),
            })
    return rows
