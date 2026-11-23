"""Retention and raw-speed discontinuity proxies, not artifact truth."""
import numpy as np

from ..config import EYES
from ..processing.robust import speed, speed_threshold


def jump_coverage(t, x, threshold, removed):
    finite = np.isfinite(x)
    edges = finite[:-1] & finite[1:]
    jumps = np.zeros(len(t) - 1, dtype=bool)
    if np.isfinite(threshold):
        difference = np.diff(x)
        jumps[edges] = np.abs(difference[edges] / np.diff(t)[edges]) > threshold
    starts = np.flatnonzero(jumps & ~np.r_[False, jumps[:-1]])
    stops = np.flatnonzero(jumps & ~np.r_[jumps[1:], False]) + 1
    # A jump episode is covered only if no above-threshold edge remains intact.
    intact = ~(removed[:-1] | removed[1:])
    prefix = np.r_[0, intact.cumsum()]
    covered = int(np.count_nonzero(prefix[starts] == prefix[stops]))
    total = len(starts)
    return total, covered, (100 * covered / total if total else np.nan)


def quality_summary(recording, cleaned, pipeline, config):
    t = cleaned.time_s.to_numpy(dtype=float)
    rows = []
    for eye in EYES:
        original = recording.samples[f"pupildiameter_{eye}"].to_numpy(dtype=float)
        output = cleaned[f"pupildiameter_{eye}"].to_numpy(dtype=float)
        observed = np.isfinite(original)
        kept = observed & np.isfinite(output)
        # Raw reports diagnostic flags but does not reject observations.
        removed = observed & ~kept
        raw_speed = speed(t, original)
        threshold = speed_threshold(raw_speed, config.speed_mad_multiplier)
        total, covered, pct = jump_coverage(t, original, threshold, removed)
        count = int(observed.sum())
        rows.append({
            "recording": recording.path.stem,
            "participant": recording.participant,
            "task": recording.task,
            "eye": eye,
            "method": pipeline,
            "observed_samples": count,
            "retained_samples": int(kept.sum()),
            "retained_pct": (100 * kept.sum() / count if count else np.nan),
            "raw_jump_episodes": total,
            "covered_jump_episodes": covered,
            "jump_coverage_pct": pct,
        })
    return rows
