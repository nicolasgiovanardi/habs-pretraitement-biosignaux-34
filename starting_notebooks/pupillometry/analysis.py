"""Primary preprocessing-quality comparison across all nine fixed-threshold methods.

Not a matched-retention experiment or a ground-truth artifact benchmark.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from .config import BATCH_PIPELINES


def summarize(quality_path, probes_path, out_dir):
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

    counts = ["observed_samples", "retained_samples",
              "raw_jump_episodes", "covered_jump_episodes"]
    participant = q.groupby(["participant", "method"], as_index=False)[counts].sum()
    participant["retained_pct"] = np.where(
        participant.observed_samples > 0,
        100 * participant.retained_samples / participant.observed_samples, np.nan
    )
    participant["jump_coverage_pct"] = np.where(
        participant.raw_jump_episodes > 0,
        100 * participant.covered_jump_episodes / participant.raw_jump_episodes, np.nan
    )
    # These are means of recording-eye speed summaries, not pooled-sample quantiles.
    diagnostics = ["median_abs_speed_mm_s", "p95_abs_speed_mm_s",
                   "unchanged_retained_pct"]
    groups = q.groupby(["participant", "method"], as_index=False)
    for metric in diagnostics:
        if metric in q.columns:
            by_person = groups[metric].mean()
            participant = participant.merge(by_person, on=["participant", "method"],
                                            validate="one_to_one")
        else:
            participant[metric] = np.nan

    if {"residual_discontinuities", "evaluated_pair_duration_s"}.issubset(q.columns):
        summed = groups[["residual_discontinuities", "evaluated_pair_duration_s"]].sum(min_count=1)
        participant = participant.merge(summed, on=["participant", "method"],
                                        validate="one_to_one")
        exposure = participant.evaluated_pair_duration_s
        participant["residual_discontinuity_rate_per_min"] = np.where(
            exposure > 0,
            60 * participant.residual_discontinuities / exposure, np.nan)
    else:
        participant["residual_discontinuities"] = np.nan
        participant["evaluated_pair_duration_s"] = np.nan
        participant["residual_discontinuity_rate_per_min"] = np.nan
    if {"total_2s_windows", "usable_2s_windows"}.issubset(q.columns):
        window_counts = groups[["total_2s_windows", "usable_2s_windows"]].sum()
        participant = participant.merge(window_counts, on=["participant", "method"],
                                        validate="one_to_one")
        windows = participant.total_2s_windows
        participant["usable_2s_window_pct"] = np.where(
            windows > 0, 100*participant.usable_2s_windows/windows, np.nan)
    else:
        participant["usable_2s_window_pct"] = np.nan
    if "output_present_fraction" in q.columns:
        finite = groups["output_present_fraction"].mean()
        participant = participant.merge(finite, on=["participant", "method"],
                                        validate="one_to_one")
        participant["final_finite_pct"] = 100*participant.output_present_fraction
    else:
        participant["final_finite_pct"] = np.nan
    participant.to_csv(out_dir / "participant_summary.csv", index=False)

    baseline = (participant[participant.method == "mask_only"]
                .set_index("participant")[["retained_pct", "jump_coverage_pct"]])
    rows = []
    for method in BATCH_PIPELINES:
        p = participant[participant.method == method].set_index("participant")
        paired = p.join(baseline, rsuffix="_baseline", validate="one_to_one")
        observed = int(p.observed_samples.sum())
        jumps = int(p.raw_jump_episodes.sum())
        rows.append({
            "method": method,
            "participants": int(len(p)),
            "participants_with_jumps": int((p.raw_jump_episodes > 0).sum()),
            "retained_pct_pooled": 100 * p.retained_samples.sum() / observed if observed else np.nan,
            "retained_pct_participant_mean": p.retained_pct.mean(),
            "jump_coverage_pct_pooled": (100 * p.covered_jump_episodes.sum() / jumps
                                          if jumps else np.nan),
            "jump_coverage_pct_participant_mean": p.jump_coverage_pct.mean(),
            "retention_delta_pp_vs_mask_only": (
                paired.retained_pct - paired.retained_pct_baseline).mean(),
            "jump_coverage_delta_pp_vs_mask_only": (
                paired.jump_coverage_pct - paired.jump_coverage_pct_baseline).mean(),
            "residual_discontinuity_rate_per_min_participant_mean":
                p.residual_discontinuity_rate_per_min.mean(),
            "median_abs_speed_mm_s_participant_mean": p.median_abs_speed_mm_s.mean(),
            "p95_abs_speed_mm_s_participant_mean": p.p95_abs_speed_mm_s.mean(),
            "unchanged_retained_pct_participant_mean": p.unchanged_retained_pct.mean(),
            "usable_2s_window_pct_participant_mean": p.usable_2s_window_pct.mean(),
            "final_finite_pct_participant_mean": p.final_finite_pct.mean(),
        })
    comparison = pd.DataFrame(rows)
    comparison.to_csv(out_dir / "comparison.csv", index=False)

    probes = pd.read_csv(probes_path)
    if not probes.empty:
        summary = probes.groupby(["scenario", "method"], as_index=False)[[
            "injection_sites", "newly_left_rejected", "newly_right_rejected",
            "newly_both_rejected", "newly_either_rejected",
        ]].sum()
        for column in ("newly_left_rejected", "newly_right_rejected",
                       "newly_both_rejected", "newly_either_rejected"):
            summary[column.replace("newly_", "") + "_pct"] = np.where(
                summary.injection_sites > 0,
                100 * summary[column] / summary.injection_sites, np.nan
            )
    else:
        summary = pd.DataFrame(columns=[
            "scenario", "method", "injection_sites", "left_rejected_pct",
            "right_rejected_pct", "both_rejected_pct", "either_rejected_pct"
        ])
    summary.to_csv(out_dir / "probe_summary.csv", index=False)

    def fmt(x):
        return f"{x:.2f}" if pd.notna(x) else "N/A"

    lines = [
        "# Nine-method descriptive comparison", "",
        f"Participants: {q.participant.nunique()}; recording-eyes: {q[key].drop_duplicates().shape[0]}.",
        "All methods were evaluated on the same recordings at their declared fixed thresholds.",
        "", "| Method | Retained % | Final finite % | Usable 2-s windows % | Raw jump coverage % | Residual jumps/min | Median speed (mm/s) | P95 speed (mm/s) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for item in comparison.itertuples():
        lines.append(
            f"| `{item.method}` | {fmt(item.retained_pct_participant_mean)} | "
            f"{fmt(item.final_finite_pct_participant_mean)} | "
            f"{fmt(item.usable_2s_window_pct_participant_mean)} | "
            f"{fmt(item.jump_coverage_pct_participant_mean)} | "
            f"{fmt(item.residual_discontinuity_rate_per_min_participant_mean)} | "
            f"{fmt(item.median_abs_speed_mm_s_participant_mean)} | "
            f"{fmt(item.p95_abs_speed_mm_s_participant_mean)} |"
        )
    lines.extend([
        "", "## Interpretation", "",
        "These methods generally retain different fractions of data. Higher raw jump",
        "coverage at lower retention is not evidence of a superior detector at",
        "equal data loss. The jump episodes are defined from raw speed, not",
        "independently adjudicated artifacts. Pooled and participant-level values",
        "are both in `comparison.csv`; missing jump episodes are excluded from",
        "the participant-level coverage mean. Synthetic controls evaluate only",
        "curvature and the two binocular rules, and are not natural artifact truth.",
        "All columns are participant means: residual jumps/min uses valid-pair",
        "exposure within each participant, and speed summaries first average",
        "recording-eye medians/95th percentiles within each participant.",
        "These speed summaries are not pooled quantiles of all samples.",
        "Usable windows are nonoverlapping 2-second intervals retaining at least",
        "80% of samples; they are not video trials. The numerator and denominator",
        "of usable-window coverage are summed within participant first.",
        "Eye timestamps are reconstructed from BDF export metadata.",
        "",
    ])
    (out_dir / "analysis.md").write_text("\n".join(lines), encoding="utf-8")
    return comparison
