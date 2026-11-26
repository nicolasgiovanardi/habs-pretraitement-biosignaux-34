"""Participant-balanced preservation summaries from saved counts."""
import numpy as np
import pandas as pd
from pathlib import Path
from src.evaluation.reporting import write_summary
from src.pupillometry.config import BATCH_PIPELINES


def gap_metrics(frame, keys):
    """Pool counts before computing conditional reconstruction errors."""
    g = frame.groupby(keys)[["eligible_gaps", "reconstructed_gaps", "scored_samples",
                             "squared_error_sum", "absolute_error_sum"]].sum()
    scored = g.scored_samples.where(g.scored_samples > 0)
    return pd.DataFrame({
        "success_pct": 100*g.reconstructed_gaps/g.eligible_gaps.where(g.eligible_gaps > 0),
        "rmse_mm": np.sqrt(g.squared_error_sum/scored),
        "mae_mm": g.absolute_error_sum/scored,
    }), scored


def pulse_metrics(frame, keys):
    """Pool counts before measuring preservation of the shared smooth pulse."""
    p = frame.groupby(keys)[[
        "baseline_valid_pulse_samples", "newly_rejected_pulse_samples",
        "baseline_valid_pulse_peaks", "retained_pulse_peaks", "measurable_pulses",
        "amplitude_abs_error_sum_mm", "peak_time_abs_error_sum_s"]].sum()
    samples = p.baseline_valid_pulse_samples.where(p.baseline_valid_pulse_samples > 0)
    peaks = p.baseline_valid_pulse_peaks.where(p.baseline_valid_pulse_peaks > 0)
    measured = p.measurable_pulses.where(p.measurable_pulses > 0)
    return pd.DataFrame({
        "new_pulse_rejection_pct": 100*p.newly_rejected_pulse_samples/samples,
        "pulse_peak_retention_pct": 100*p.retained_pulse_peaks/peaks,
        "pulse_amplitude_mae_mm": p.amplitude_abs_error_sum_mm/measured,
        "pulse_peak_time_mae_s": p.peak_time_abs_error_sum_s/measured,
    }), samples


def summarize_preservation(out_dir):
    """Aggregate within participant before averaging over participants."""
    out_dir = Path(out_dir)
    gap = pd.read_csv(out_dir/"synthetic_gaps.csv")
    pulse = pd.read_csv(out_dir/"synthetic_pulses.csv")
    quality = pd.read_csv(out_dir/"comparison.csv")
    summary = quality.set_index("method").reindex(BATCH_PIPELINES)
    keys = ["method", "participant"]
    for duration, tag in ((.1, "100ms"), (.2, "200ms")):
        metrics, scored = gap_metrics(gap.loc[np.isclose(gap.gap_duration_s, duration)], keys)
        for name, value in metrics.groupby(level="method").mean().items():
            summary[f"gap_{tag}_{name}_participant_mean"] = value
        summary[f"gap_{tag}_participants_scored"] = scored.groupby(level="method").count().reindex(summary.index, fill_value=0)
    metrics, samples = pulse_metrics(pulse, keys)
    summary = summary.join(metrics.groupby(level="method").mean().add_suffix("_participant_mean"))
    summary["pulse_participants_scored"] = samples.groupby(level="method").count().reindex(summary.index, fill_value=0)
    summary = summary.reset_index()
    summary.to_csv(out_dir/"three_pillars.csv", index=False)
    columns = ["method", "retained_pct_participant_mean",
               "residual_discontinuity_rate_per_min_participant_mean",
               "jump_coverage_pct_participant_mean",
               "new_pulse_rejection_pct_participant_mean",
               "gap_100ms_success_pct_participant_mean",
               "gap_100ms_rmse_mm_participant_mean"]
    write_summary(out_dir/"three_pillars.md", "Three-pillar pupil preprocessing evaluation",
                  "Participant-balanced means; gap errors are conditional on successful interpolation. "
                  "Detectors only mask. Jumps and injected pulses are proxies, not natural artifact labels. "
                  "No video synchronization or emotion labels are used.", summary[columns], digits=3)
    return summary
