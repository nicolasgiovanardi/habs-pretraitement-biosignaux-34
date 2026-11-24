"""Run the eye-only study and its paired, participant-level comparisons."""
import argparse
from pathlib import Path

from joblib import Parallel, delayed, parallel_config
import numpy as np
import pandas as pd

from .batch import run_batch
from .config import BATCH_PIPELINES, EYES, PupilConfig
from .data.loader import discover_recordings, load_pupil_recording
from .evaluation.paired import paired_report
from .evaluation.study_plots import plot_study
from .evaluation.perturbations import artifact_probes
from .processing.pipeline import clean_pupil
from .validation.bdi_budgets import matched_peaks, report_budgets
from .validation.run import PILOT
from .validation.robustness import robustness_grid
from .validation.sensitivity import sensitivity_rows, clock_sensitivity


def study_recording(path, config):
    rec = load_pupil_recording(path)
    retained = {}
    for method in BATCH_PIPELINES:
        output = clean_pupil(rec.samples, method, config)
        retained[method] = {eye: np.isfinite(output[f"pupildiameter_{eye}"].to_numpy())
                            for eye in EYES}
    return (artifact_probes(rec, retained, config), matched_peaks(rec, retained, config),
            sensitivity_rows(rec, retained, config), clock_sensitivity(rec, retained, config))


def run_study(data_dir, out_dir, *, participants=None, n_jobs=3, held_out=False):
    out = Path(out_dir)
    config = PupilConfig()
    if held_out:
        cohort = {p.parent.name for p in discover_recordings(Path(data_dir), "CURATED")} - PILOT
        participants = sorted(cohort if participants is None else cohort.intersection(participants))
    run_batch(data_dir, out, participants=participants, config=config, continue_on_error=True, n_jobs=n_jobs)
    paired_report(out)
    inventory = set(pd.read_csv(out / "recordings.csv").recording)
    paths = [p for p in discover_recordings(Path(data_dir), "CURATED") if p.stem in inventory]
    with parallel_config(backend="loky", inner_max_num_threads=1):
        output = Parallel(n_jobs=n_jobs)(delayed(study_recording)(p, config) for p in paths)
    probes, budgets, sensitivity, timing = (pd.DataFrame(row for block in group for row in block)
                                   for group in zip(*output))
    timing.to_csv(out / "bdi_timebase_sensitivity.csv", index=False)
    report_budgets(budgets, out)
    plot_study(out)
    probes.to_csv(out / "paired_injections.csv", index=False)
    group = ["participant", "method", "scenario", "sign", "injected_eye"]
    counts = probes.groupby(group).sum(numeric_only=True)
    for name, numerator, denominator in (
        ("detection_pct", "detected", "events"), ("center_pct", "center_rejected", "events"),
        ("affected_pct", "affected_rejected", "affected_samples"),
        ("collateral_pct", "flank_rejected", "retained_flank_samples"),
    ):
        counts[name] = 100 * counts[numerator] / counts[denominator].replace(0, np.nan)
    counts.to_csv(out / "injection_participants.csv")
    sensitivity.to_csv(out / "sensitivity.csv", index=False)
    group = sensitivity.groupby(["participant", "variant"]).sum(numeric_only=True)
    for name, numerator, denominator, scale in (
        ("retention_pct", "retained_samples", "observed_samples", 100),
        ("residual_jumps_min", "residual_discontinuities", "evaluated_pair_duration_s", 60),
        ("pulse_loss_pct", "newly_rejected_pulse_samples", "baseline_valid_pulse_samples", 100),
    ):
        group[name] = scale * group[numerator] / group[denominator].replace(0, np.nan)
    group[["retention_pct", "residual_jumps_min", "pulse_loss_pct"]].to_csv(out / "sensitivity_participants.csv")
    robustness_grid(config).to_csv(out / "simulated_robustness.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--participant", action="append", dest="participants")
    parser.add_argument("--held-out", action="store_true", help="Exclude all four calibration participant IDs")
    parser.add_argument("--n-jobs", type=int, default=3)
    run_study(**vars(parser.parse_args()))
