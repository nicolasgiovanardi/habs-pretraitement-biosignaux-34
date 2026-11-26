"""Curvature ablation and scaling experiments for HABS pupil preprocessing."""
import argparse
import json
import numpy as np
import pandas as pd
from collections import defaultdict
from joblib import Parallel, delayed, parallel_config
from pathlib import Path
from src.evaluation.reporting import write_summary
from src.experiments.ablation.common import (
    AMPLITUDES_MM, CURVATURE_THRESHOLD_MM, DURATIONS_S,
    TARGET_RATES_HZ, THRESHOLDS_MM,
    WINDOW_POINTS, _base_signal, _participant_seed,
    load_curvature_recording,
)
from src.experiments.ablation.morphology import (
    _aggregate_injections, artifact_sensitivity_rows,
    neighborhood_rows,
)
from src.experiments.ablation.perturbations import (
    _aggregate_noise, noise_missingness_rows, sampling_rate_rows,
)
from src.experiments.ablation.thresholds import (
    cohort_size_scaling, threshold_generalization,
    threshold_rows,
)
from src.experiments.validation import PILOT
from src.pupillometry.config import PupilConfig
from src.pupillometry.loader import MissingOculometryError, discover_recordings


def analyze_participant(participant, paths, config, replicates, seed):
    threshold_out, injection_out, neighborhood_out = [], [], []
    noise_out, sampling_out, score_chunks = [], [], []
    for path in paths:
        try:
            rec = load_curvature_recording(path)
        except MissingOculometryError:
            continue
        t = rec.samples.time_s.to_numpy(dtype=float)
        for eye_index, eye in enumerate(("left", "right")):
            x = rec.samples[f"pupildiameter_{eye}"].to_numpy(dtype=float)
            base_invalid, valid, score = _base_signal(t, x, config)
            finite_scores = score[np.isfinite(score) & valid]
            if len(finite_scores):
                score_chunks.append(finite_scores)
            threshold_out.extend(threshold_rows(rec, eye, t, x, base_invalid, score, config))
            injection_out.extend(artifact_sensitivity_rows(rec, eye, t, x, valid, score))
            neighborhood_out.extend(neighborhood_rows(rec, eye, t, x, base_invalid, valid, config))
            local_seed = _participant_seed(seed+eye_index, path.stem)
            noise_out.extend(noise_missingness_rows(rec, eye, t, x, valid,
                                                    replicates=replicates, seed=local_seed))
            sampling_out.extend(sampling_rate_rows(rec, eye, t, x, valid))
    scores = np.concatenate(score_chunks) if score_chunks else np.array([], dtype=float)
    participant_threshold = float(np.quantile(scores, .977)) if len(scores) else np.nan
    return dict(participant=participant, participant_threshold_mm=participant_threshold,
                threshold_score_samples=int(len(scores)), threshold=threshold_out,
                injections=_aggregate_injections(injection_out),
                neighborhood=neighborhood_out, noise=_aggregate_noise(noise_out),
                sampling=sampling_out)


def run_curvature_experiments(data_dir, out_dir, *, participants=None,
                              include_pilot=False, max_recordings=None,
                              n_jobs=3, replicates=3, cohort_repeats=200, seed=42):
    data_dir, out = Path(data_dir).resolve(), Path(out_dir).resolve()
    if data_dir == out or data_dir in out.parents:
        raise ValueError("Output directory must be outside the dataset")
    paths = discover_recordings(data_dir, "CURATED")
    if not include_pilot:
        paths = [p for p in paths if p.parent.name not in PILOT]
    if participants is not None:
        wanted = set(participants)
        paths = [p for p in paths if p.parent.name in wanted]
    if max_recordings is not None:
        if max_recordings < 1:
            raise ValueError("max_recordings must be positive")
        paths = paths[:max_recordings]
    if not paths:
        raise FileNotFoundError("No CURATED recordings in the selected cohort")
    if n_jobs < 1 or replicates < 1 or cohort_repeats < 1:
        raise ValueError("n_jobs, replicates and cohort_repeats must be positive")
    paths_by_participant = defaultdict(list)
    for path in paths:
        paths_by_participant[path.parent.name].append(path)
    config = PupilConfig()
    with parallel_config(backend="loky", inner_max_num_threads=1):
        results = Parallel(n_jobs=n_jobs)(
            delayed(analyze_participant)(participant, sorted(person_paths), config,
                                         replicates, seed)
            for participant, person_paths in sorted(paths_by_participant.items()))
    tables = {key: [row for result in results for row in result[key]]
              for key in ("threshold", "injections", "neighborhood", "noise", "sampling")}
    participant_thresholds = {r["participant"]: r["participant_threshold_mm"] for r in results}
    score_counts = {r["participant"]: r["threshold_score_samples"] for r in results}
    for participant, count in score_counts.items():
        participant_thresholds[participant+"_n"] = count
    calibration, generalization, global_threshold = threshold_generalization(
        paths_by_participant, participant_thresholds, seed, config)
    scaling = cohort_size_scaling(tables["threshold"], repeats=cohort_repeats, seed=seed)
    out.mkdir(parents=True, exist_ok=True)
    outputs = {
        "curvature_threshold_sensitivity.csv": tables["threshold"],
        "curvature_amplitude_duration.csv": tables["injections"],
        "curvature_neighborhood_ablation.csv": tables["neighborhood"],
        "curvature_noise_missingness.csv": tables["noise"],
        "curvature_sampling_rate.csv": tables["sampling"],
        "curvature_threshold_calibration.csv": calibration,
        "curvature_threshold_generalization.csv": generalization,
        "curvature_cohort_scaling.csv": scaling,
    }
    for filename, rows in outputs.items():
        pd.DataFrame(rows).to_csv(out/filename, index=False)
    metadata = dict(
        blink_mask_version=config.blink_mask_version,
        participants=len(paths_by_participant), recordings=len(paths),
        excluded_pilot=not include_pilot, pilot_ids=sorted(PILOT),
        production_threshold_mm=CURVATURE_THRESHOLD_MM,
        development_global_threshold_mm=(global_threshold if np.isfinite(global_threshold) else None),
        threshold_grid_mm=list(THRESHOLDS_MM), target_rates_hz=list(TARGET_RATES_HZ),
        amplitude_grid_mm=list(AMPLITUDES_MM), duration_grid_s=list(DURATIONS_S),
        neighborhood_points=list(WINDOW_POINTS), noise_replicates=replicates,
        cohort_subsample_repeats=cohort_repeats, seed=seed,
        timestamp_source="uniform estimate from BDF export metadata",
        video_alignment_used=False)
    (out/"curvature_experiment_metadata.json").write_text(json.dumps(metadata, indent=2))
    write_summary(out/"curvature_experiments.md", "Curvature ablation and scaling experiments",
                  f"Participants: {metadata['participants']}; recordings: {metadata['recordings']}; global cutoff: {global_threshold:.4f} mm. "
                  "See CSVs, curvature_experiment_metadata.json and docs/CURVATURE_EXPERIMENTS.md. "
                  "Raw jumps and synthetic probes are not natural artifact labels.")
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--participant", action="append", dest="participants")
    parser.add_argument("--include-pilot", action="store_true")
    parser.add_argument("--max-recordings", type=int)
    parser.add_argument("--n-jobs", type=int, default=3)
    parser.add_argument("--replicates", type=int, default=3)
    parser.add_argument("--cohort-repeats", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    result = run_curvature_experiments(**vars(args))
    print(f"Curvature experiments processed {result['participants']} participants "
          f"and {result['recordings']} recordings.")
