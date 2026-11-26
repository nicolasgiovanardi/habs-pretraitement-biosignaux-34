"""Nine-method participant summaries, preservation and Pareto comparisons."""
import numpy as np
import pandas as pd
from pathlib import Path
from src.evaluation.metrics.preservation_summary import gap_metrics, pulse_metrics
from src.evaluation.reporting import write_summary
from src.pupillometry.config import BATCH_PIPELINES


def summarize(quality_path, out_dir):
    """Summarize paired recording-eyes, then aggregate equally by participant."""
    out_dir = Path(out_dir)
    q = pd.read_csv(quality_path)
    key = ["participant", "recording", "eye"]
    expected = set(BATCH_PIPELINES)
    if q.empty or q.duplicated(key + ["method"]).any():
        raise ValueError("Quality table must have distinct recording-eye-method rows")
    groups = q.groupby(key, dropna=False)
    if any(set(g.method) != expected for _, g in groups):
        raise ValueError("Each recording-eye must contain all nine methods")
    if (groups.observed_samples.nunique() > 1).any():
        raise ValueError("Observed sample counts must be common across methods")
    if (groups.raw_jump_episodes.nunique() > 1).any():
        raise ValueError("Raw jump counts must be common across methods")
    if (q.retained_samples > q.observed_samples).any():
        raise ValueError("Retained samples cannot exceed observed samples")

    groups = q.groupby(["participant", "method"])
    counts = ["observed_samples", "retained_samples", "raw_jump_episodes", "covered_jump_episodes"]
    participant = groups[counts].sum()
    participant["retained_pct"] = 100*participant.retained_samples/participant.observed_samples.replace(0, np.nan)
    participant["jump_coverage_pct"] = 100*participant.covered_jump_episodes/participant.raw_jump_episodes.replace(0, np.nan)
    # Average recording-eye summaries, not pooled-sample quantiles.
    for metric in ("median_abs_speed_mm_s", "p95_abs_speed_mm_s", "unchanged_retained_pct"):
        participant[metric] = groups[metric].mean() if metric in q else np.nan
    residual = ["residual_discontinuities", "evaluated_pair_duration_s"]
    if set(residual) <= set(q):
        participant[residual] = groups[residual].sum(min_count=1)
    else:
        participant[residual] = np.nan
    participant["residual_discontinuity_rate_per_min"] = (
        60*participant.residual_discontinuities/participant.evaluated_pair_duration_s.where(
            participant.evaluated_pair_duration_s > 0))
    windows = ["total_2s_windows", "usable_2s_windows"]
    if set(windows) <= set(q):
        participant[windows] = groups[windows].sum()
        participant["usable_2s_window_pct"] = (
            100*participant.usable_2s_windows/participant.total_2s_windows.where(participant.total_2s_windows > 0))
    else:
        participant["usable_2s_window_pct"] = np.nan
    if "output_present_fraction" in q:
        participant["output_present_fraction"] = groups.output_present_fraction.mean()
        participant["final_finite_pct"] = 100*participant.output_present_fraction
    else:
        participant["final_finite_pct"] = np.nan
    participant = participant.reset_index()
    participant.to_csv(out_dir / "participant_summary.csv", index=False)

    p = participant.set_index(["participant", "method"])
    baseline = p.xs("mask_only", level="method")
    groups = p.groupby("method")
    totals = groups[counts].sum()
    averages = groups[[
        "retained_pct", "jump_coverage_pct", "residual_discontinuity_rate_per_min",
        "median_abs_speed_mm_s", "p95_abs_speed_mm_s", "unchanged_retained_pct",
        "usable_2s_window_pct", "final_finite_pct"]].mean().add_suffix("_participant_mean")
    deltas = (p[["retained_pct", "jump_coverage_pct"]] -
              baseline[["retained_pct", "jump_coverage_pct"]]).groupby("method").mean()
    comparison = pd.DataFrame({
        "participants": groups.size(),
        "participants_with_jumps": p.raw_jump_episodes.gt(0).groupby("method").sum(),
        "retained_pct_pooled": 100*totals.retained_samples/totals.observed_samples.replace(0, np.nan),
        "retained_pct_participant_mean": averages.retained_pct_participant_mean,
        "jump_coverage_pct_pooled": 100*totals.covered_jump_episodes/totals.raw_jump_episodes.replace(0, np.nan),
        "jump_coverage_pct_participant_mean": averages.jump_coverage_pct_participant_mean,
        "retention_delta_pp_vs_mask_only": deltas.retained_pct,
        "jump_coverage_delta_pp_vs_mask_only": deltas.jump_coverage_pct,
    }).join(averages.drop(columns=["retained_pct_participant_mean", "jump_coverage_pct_participant_mean"]))
    comparison = comparison.reindex(BATCH_PIPELINES).reset_index()
    comparison.to_csv(out_dir / "comparison.csv", index=False)

    columns = {
        "method": "Method",
        "retained_pct_participant_mean": "Retained %",
        "final_finite_pct_participant_mean": "Final finite %",
        "usable_2s_window_pct_participant_mean": "Usable 2-s windows %",
        "jump_coverage_pct_participant_mean": "Raw jump coverage %",
        "residual_discontinuity_rate_per_min_participant_mean": "Residual jumps/min",
        "median_abs_speed_mm_s_participant_mean": "Median speed (mm/s)",
        "p95_abs_speed_mm_s_participant_mean": "P95 speed (mm/s)",
    }
    write_summary(out_dir/"analysis.md", "Nine-method descriptive comparison",
                  f"Participants: {q.participant.nunique()}; recording-eyes: {q[key].drop_duplicates().shape[0]}. "
                  "Participant-balanced means at fixed parameters. Raw jumps are proxies; speed summaries average recording-eye summaries. "
                  "Timestamps use the reconstructed export grid.",
                  comparison[list(columns)].rename(columns=columns), digits=2)
    return comparison


def paired_report(folder):
    folder = Path(folder)
    keys = ["participant", "method"]
    people = pd.read_csv(folder / "participant_summary.csv").set_index(keys)
    quality = pd.read_csv(folder / "quality.csv")
    for metric in ("longest_valid_run_s", "longest_missing_run_s"):
        people[metric] = quality.groupby(keys)[metric].mean()
    pulses, _ = pulse_metrics(pd.read_csv(folder / "synthetic_pulses.csv"), keys)
    people["pulse_rejection_pct"] = pulses.new_pulse_rejection_pct
    people["pulse_peak_retention_pct"] = pulses.pulse_peak_retention_pct
    people["pulse_amplitude_mae_mm"] = pulses.pulse_amplitude_mae_mm
    people["pulse_peak_mae_ms"] = 1000*pulses.pulse_peak_time_mae_s
    for duration, group in pd.read_csv(folder / "synthetic_gaps.csv").groupby("gap_duration_s"):
        metrics, _ = gap_metrics(group, keys)
        tag = f"gap_{duration * 1000:.0f}ms"
        for name in ("rmse_mm", "mae_mm", "success_pct"):
            people[f"{tag}_{name}"] = metrics[name]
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


def summarize_probes(probes, out):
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
