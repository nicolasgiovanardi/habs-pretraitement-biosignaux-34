"""Report marker-defined trial coverage without deleting any measurements.

Related papers:
- Kret & Sjak-Shie (2019), Preprocessing pupil size data: Guidelines and code.
  Step 4 discusses segment missingness: https://doi.org/10.3758/s13428-018-1075-y
- Mathôt & Vilotijević (2023), Methods in cognitive pupillometry: Design,
  preprocessing, and statistical analysis. Trial quality and missing-data checks:
  https://doi.org/10.3758/s13428-022-01957-7
- Schwartz et al. (2026), eyeris: A Flexible, Extensible, and Reproducible
  Pupillometry Preprocessing Framework in R. Reproducible quality reporting:
  https://doi.org/10.1111/psyp.70375

Coverage denominators, separation of observed/interpolated availability, and
the configurable 80% retained-observed trial rule are project definitions.
The cutoff is not a universal recommendation or an exact eyeris replication.
Raw finite samples may still contain artefacts; retention is reported per eye.
"""

import numpy as np
import pandas as pd

from ..config import EYES, PupilConfig


def sample_coverage(original, output, flagged, interpolated, pipeline):
    observed = np.isfinite(original)
    retained = observed & np.isfinite(output) & ~interpolated
    if pipeline != "raw":
        retained &= ~flagged
    return {"retained_observed_coverage_pct": 100 * retained.mean(),
            "unchanged_retained_pct": (100 * np.mean(output[retained] == original[retained])
                                       if retained.any() else np.nan),
            "final_available_coverage_pct": 100 * np.isfinite(output).mean(),
            "observed_retention_pct": (100 * retained.sum() / observed.sum()
                                       if observed.any() else np.nan)}



def trial_quality(recording, cleaned, pipeline, trials, config=PupilConfig()):
    rows = []
    t = recording.samples.time_s.to_numpy()
    for trial in trials:
        marker_ok = trial["marker_status"] == "ok"
        inside = (t >= trial["start_s"]) & (t < trial["end_s"])
        complete = t[0] <= trial["start_s"] and t[-1] + np.median(np.diff(t)) >= trial["end_s"]
        for eye in EYES:
            raw = recording.samples[f"pupildiameter_{eye}"].to_numpy()[inside]
            output = cleaned[f"pupildiameter_{eye}"].to_numpy()[inside]
            flagged = cleaned[f"{eye}_flagged"].to_numpy()[inside]
            filled = cleaned[f"{eye}_interpolated"].to_numpy()[inside]
            metrics = sample_coverage(raw, output, flagged, filled, pipeline) if inside.any() else {}
            coverage = metrics.get("retained_observed_coverage_pct", np.nan)
            rows.append({"recording": recording.path.stem, "participant": recording.participant,
                         "pipeline": pipeline, "eye": eye, **trial, "samples": len(raw), **metrics,
                         "input_missing_pct": 100 * (~np.isfinite(raw)).mean() if len(raw) else np.nan,
                         "interpolated_pct": 100 * filled.mean() if len(raw) else np.nan,
                         "rejected_observed_pct": (100 * (np.isfinite(raw) & flagged).sum()
                                                   / np.isfinite(raw).sum()
                                                   if pipeline != "raw" and np.isfinite(raw).any() else
                                                   0.0 if np.isfinite(raw).any() else np.nan),
                         "retained_trial": bool(marker_ok and complete and coverage >= 100 * (1 - config.max_trial_missing_fraction)),
                         "status": (trial["marker_status"] if not marker_ok else
                                    "ok" if complete and len(raw) else "incomplete_eye_coverage")})
    return pd.DataFrame(rows)
