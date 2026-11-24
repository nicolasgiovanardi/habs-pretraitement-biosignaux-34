"""Participant-balanced primary outcomes, Pareto frontier."""
from pathlib import Path

import numpy as np
import pandas as pd


def paired_report(folder):
    folder = Path(folder)
    keys = ["participant", "method"]
    people = pd.read_csv(folder / "participant_summary.csv").set_index(keys)
    quality = pd.read_csv(folder / "quality.csv")
    for metric in ("longest_valid_run_s", "longest_missing_run_s"):
        people[metric] = quality.groupby(keys)[metric].mean()
    pulses = pd.read_csv(folder / "synthetic_pulses.csv").groupby(keys).sum(numeric_only=True)
    for metric, numerator, denominator, scale in (
        ("pulse_rejection_pct", "newly_rejected_pulse_samples", "baseline_valid_pulse_samples", 100),
        ("pulse_peak_retention_pct", "retained_pulse_peaks", "baseline_valid_pulse_peaks", 100),
        ("pulse_amplitude_mae_mm", "amplitude_abs_error_sum_mm", "measurable_pulses", 1),
        ("pulse_peak_mae_ms", "peak_time_abs_error_sum_s", "measurable_pulses", 1000),
    ):
        people[metric] = scale * pulses[numerator] / pulses[denominator].replace(0, np.nan)
    gaps = pd.read_csv(folder / "synthetic_gaps.csv")
    for duration, group in gaps.groupby("gap_duration_s"):
        sums = group.groupby(keys).sum(numeric_only=True)
        samples = sums.scored_samples.replace(0, np.nan)
        tag = f"gap_{duration * 1000:.0f}ms"
        people[tag + "_rmse_mm"] = np.sqrt(sums.squared_error_sum / samples)
        people[tag + "_mae_mm"] = sums.absolute_error_sum / samples
        people[tag + "_success_pct"] = 100 * sums.reconstructed_gaps / sums.eligible_gaps.replace(0, np.nan)
    people.to_csv(folder / "participant_outcomes.csv")
    coordinates = ["retained_pct", "jump_coverage_pct"]
    complete = people[coordinates].unstack().dropna()
    if len(complete):
        frontier = complete.mean().unstack(level=0)
        frontier["pareto"] = [
            not ((frontier.ge(point).all(axis=1)) & frontier.gt(point).any(axis=1)).any()
            for _, point in frontier.iterrows()
        ]
        frontier["participants"] = len(complete)
    else:
        frontier = pd.DataFrame(columns=coordinates + ["pareto", "participants"])
    frontier.to_csv(folder / "pareto.csv", index_label="method")
    task = quality.groupby(["task", *keys])[["covered_jump_episodes", "raw_jump_episodes",
                                              "observed_samples", "retained_samples"]].sum()
    task["coverage_pct"] = 100 * task.covered_jump_episodes / task.raw_jump_episodes.replace(0, np.nan)
    task["retained_pct"] = 100 * task.retained_samples / task.observed_samples.replace(0, np.nan)
    task.to_csv(folder / "task_participants.csv")
