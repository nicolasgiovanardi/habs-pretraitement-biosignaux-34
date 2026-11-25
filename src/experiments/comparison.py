"""Nine-method study: quality, preservation and participant comparisons."""
import numpy as np
import pandas as pd
import argparse
import json
from pathlib import Path
from src.pupillometry.config import BATCH_PIPELINES, PupilConfig, EYES
from dataclasses import asdict
from joblib import Parallel, delayed, parallel_config
from src.pupillometry.loader import (
    discover_recordings,
    load_pupil_recording,
    MissingOculometryError,
)
from src.evaluation.metrics import (
    quality_summary,
    synthetic_gap_rows,
    synthetic_pulse_rows,
    summarize_preservation,
    artifact_probes,
)
from src.pupillometry.clear import clean_pupil
from src.experiments.validation import PILOT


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
        "the participant-level coverage mean.",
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


def batch_recording(path, config, continue_on_error):
    inventories, quality, skipped, gaps, pulses = [], [], [], [], []
    try:
        recording = load_pupil_recording(path)
    except MissingOculometryError as exc:
        if not continue_on_error:
            raise
        skipped.append({"recording": path.stem, "reason": str(exc)})
        return [], [], skipped, [], []
    retained = {}
    for method in BATCH_PIPELINES:
        cleaned = clean_pupil(recording.samples, method, config)
        quality.extend(quality_summary(recording, cleaned, method, config))
        retained[method] = {
            eye: (np.isfinite(recording.samples[f"pupildiameter_{eye}"].to_numpy())
                  & np.isfinite(cleaned[f"pupildiameter_{eye}"].to_numpy()))
            for eye in ("left", "right")
        }
    gaps.extend(synthetic_gap_rows(recording, retained))
    pulses.extend(synthetic_pulse_rows(recording, retained, config))
    inventories.append({
        "recording": path.stem,
        "participant": recording.participant,
        "task": recording.task,
        "samples": len(recording.samples),
        "effective_rate_hz": recording.info["effective_rate_hz"],
        "reconstructed_rate_hz": recording.info["reconstructed_rate_hz"],
        "rate_discrepancy_percent": recording.info["rate_discrepancy_percent"],
        "timebase_grid_drift_s": recording.info["timebase_grid_drift_s"],
    })
    return inventories, quality, skipped, gaps, pulses


def run_batch(data_dir, out_dir, *, participants=None, max_recordings=None,
              continue_on_error=False, config=None, n_jobs=1):
    data_dir, out_dir = Path(data_dir).resolve(), Path(out_dir).resolve()
    if data_dir == out_dir or data_dir in out_dir.parents:
        raise ValueError("Output directory must be outside the dataset")
    paths = discover_recordings(data_dir, "CURATED")
    if participants is not None:
        paths = [p for p in paths if p.parent.name in set(participants)]
    if max_recordings is not None:
        if max_recordings < 1:
            raise ValueError("max_recordings must be positive")
        paths = paths[:max_recordings]
    if not paths:
        raise FileNotFoundError("No CURATED recordings found")
    config = PupilConfig() if config is None else config
    with parallel_config(backend="loky", inner_max_num_threads=1):
        results = Parallel(n_jobs=n_jobs)(
            delayed(batch_recording)(path, config, continue_on_error) for path in paths)
    inventories, quality, skipped, gaps, pulses = (
        [row for block in group for row in block] for group in zip(*results))
    if not inventories:
        raise RuntimeError("No recordings with oculometry were processed")
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(inventories).to_csv(out_dir / "recordings.csv", index=False)
    pd.DataFrame(quality).to_csv(out_dir / "quality.csv", index=False)
    pd.DataFrame(gaps).to_csv(out_dir / "synthetic_gaps.csv", index=False)
    pd.DataFrame(pulses).to_csv(out_dir / "synthetic_pulses.csv", index=False)
    pd.DataFrame(skipped, columns=["recording", "reason"]).to_csv(
        out_dir / "skipped.csv", index=False)
    metadata = {
        "methods": list(BATCH_PIPELINES),
        "thresholds": asdict(config),
        "processed": len(inventories),
        "skipped": len(skipped),
        "timebase": "uniform export estimate; not hardware sample times",
        "jump_proxy": "raw speed episodes; not artifact labels",
        "availability": "2-second complete windows with at least 80% finite samples",
        "gap_test": "100/200 ms held-out common-acceptance spans; common linear interpolation",
        "pulse_test": "shared binocular 0.25-mm smooth 2-second pulses; incremental rejection",
        "video_alignment": "unverified: no video timestamps or emotion labels used",
    }
    (out_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2))
    summarize(out_dir / "quality.csv", out_dir)
    summarize_preservation(out_dir)
    return metadata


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


def study_recording(path, config):
    rec = load_pupil_recording(path)
    retained = {}
    for method in BATCH_PIPELINES:
        output = clean_pupil(rec.samples, method, config)
        retained[method] = {eye: np.isfinite(output[f"pupildiameter_{eye}"].to_numpy())
                            for eye in EYES}
    return artifact_probes(rec, retained, config)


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
    probes = pd.DataFrame(row for group in output for row in group)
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--participant", action="append", dest="participants")
    parser.add_argument("--held-out", action="store_true", help="Exclude all four calibration participant IDs")
    parser.add_argument("--n-jobs", type=int, default=3)
    parser.add_argument("--batch-only", action="store_true",
                        help="Run only the nine-method quality and preservation study")
    parser.add_argument("--max-recordings", type=int)
    parser.add_argument("--continue-on-error", action="store_true")
    args = vars(parser.parse_args())
    if args.pop("batch_only"):
        args.pop("held_out")
        run_batch(**args)
    else:
        if args.pop("max_recordings") is not None:
            parser.error("--max-recordings requires --batch-only")
        args.pop("continue_on_error")
        run_study(**args)
