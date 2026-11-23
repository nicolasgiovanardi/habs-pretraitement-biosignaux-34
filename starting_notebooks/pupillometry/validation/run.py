"""Run frozen eye-only comparisons with explicit calibration and timebase audit."""
import argparse
from pathlib import Path
import zlib
from joblib import Parallel, delayed, parallel_config
import numpy as np
import pandas as pd
from ..config import BATCH_PIPELINES, EYES, PupilConfig
from ..data.discovery import discover_recordings
from ..data.loader import load_pupil_recording
from ..data.metadata import MissingOculometryError
from ..processing.pipeline import clean_eye, clean_pupil
from ..evaluation.artefact_reduction import quality_summary
from .budgets import compare_budgets
from .injections import injection_rows
from .review import prepare_review, review_candidates
from .binocular_probe import probe_recording

PILOT = {"P001", "P002", "P004", "P047"}
METHODS = ("mask_only", "mask_curvature", "mask_speed_mad", "mask_size_zscore")


def evaluate(path, max_rate_discrepancy_pct=None):
    try:
        rec = load_pupil_recording(path)
    except MissingOculometryError:
        return [], [], [], [path.stem], [], [], []
    discrepancy = abs(rec.info["rate_discrepancy_percent"])
    if max_rate_discrepancy_pct is not None and discrepancy > max_rate_discrepancy_pct:
        raise ValueError(
            f"{path}: estimated timestamp grid differs from effective rate "
            f"by {discrepancy:.3f}% (allowed {max_rate_discrepancy_pct}%)")
    config = PupilConfig()
    budgets, injections, review = [], [], []
    for eye in EYES:
        t = rec.samples.time_s.to_numpy()
        x = rec.samples[f"pupildiameter_{eye}"].to_numpy()
        rng = np.random.default_rng(zlib.crc32(f"42:{path.stem}:{eye}".encode()))
        masks = {m: clean_eye(t, x, m, config)[1] for m in METHODS}
        key = dict(participant=rec.participant, recording=path.stem, eye=eye)
        for row in compare_budgets(t, x, masks["mask_only"], config, rng):
            budgets.append(dict(**key, **row))
        for row in injection_rows(t, x, masks, config, rng):
            injections.append(dict(**key, **row))
        review.extend(review_candidates(rec, eye, masks, rng))
    binocular = probe_recording(rec, config)
    # Same held-out recording, identical quality diagnostics for every pipeline.
    competitor_quality = []
    for method in BATCH_PIPELINES:
        cleaned = clean_pupil(rec.samples, method, config)
        competitor_quality.extend(quality_summary(rec, cleaned, method, config))
    timing = {"participant": rec.participant, "recording": path.stem,
              "timestamp_source": rec.info["timestamp_source"],
              "effective_rate_hz": rec.info["effective_rate_hz"],
              "reconstructed_rate_hz": rec.info["reconstructed_rate_hz"],
              "rate_discrepancy_percent": rec.info["rate_discrepancy_percent"],
              "timebase_grid_drift_s": rec.info["timebase_grid_drift_s"]}
    return budgets, injections, review, [], [timing], binocular, competitor_quality


def run(data_dir, out_dir, *, pilot=False, n_jobs=12, max_rate_discrepancy_pct=None):
    if max_rate_discrepancy_pct is not None and (
            not np.isfinite(max_rate_discrepancy_pct) or max_rate_discrepancy_pct < 0):
        raise ValueError("Timebase discrepancy tolerance must be finite and nonnegative")
    paths = [p for p in discover_recordings(Path(data_dir), "CURATED")
             if (p.parent.name in PILOT) == pilot]
    if not paths:
        raise ValueError("No recordings for the selected cohort")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with parallel_config(backend="loky", inner_max_num_threads=1):
        results = Parallel(n_jobs=n_jobs)(
            delayed(evaluate)(p, max_rate_discrepancy_pct) for p in paths)
    budgets, injections, review, skips, timing, binocular, competitor_quality = (
        [row for block in group for row in block] for group in zip(*results))
    if not budgets:
        raise ValueError("No eye recordings in selected cohort")
    pd.DataFrame(budgets).to_csv(out / "budgets.csv", index=False)
    pd.DataFrame(injections).to_csv(out / "injections.csv", index=False)
    pd.Series(skips, name="missing_oculometry").to_csv(out / "skipped.csv", index=False)
    pd.DataFrame(timing).to_csv(out / "timing_audit.csv", index=False)
    pd.DataFrame(competitor_quality).to_csv(out / "competitor_quality.csv", index=False)
    pd.DataFrame(binocular, columns=[
        "participant", "recording", "scenario", "method",
        "injection_sites", "newly_left_rejected", "newly_right_rejected",
        "newly_both_rejected", "newly_either_rejected",
    ]).to_csv(out / "binocular_probes.csv", index=False)
    prepare_review(review, out, 42)
    print(f"Evaluated {len(paths)-len(skips)} recordings; {len(skips)} missing eye streams", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data_dir")
    parser.add_argument("out_dir")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--n-jobs", type=int, default=12)
    parser.add_argument("--max-rate-discrepancy-pct", type=float)
    run(**vars(parser.parse_args()))
