"""Three-point adaptive calibration and joint three/five-point comparison."""
import argparse
import json
import numpy as np
import pandas as pd
from dataclasses import asdict
from joblib import Parallel, delayed, parallel_config
from pathlib import Path
from src.evaluation.reporting import write_summary
from src.experiments.ablation.common import split_participants
from src.experiments.calibration.probes import (
    FIXED, MAD, MAD5, MULTIPLIERS,
    QUANTILE, evaluate_recording,
)
from src.experiments.calibration.summary import (
    COMMON, calibration_candidates, choose_multiplier,
    joint_inference, paired_differences,
    summarize,
    summarize_joint,
)
from src.experiments.validation import PILOT
from src.pupillometry.config import MAD_MULTIPLIER, PupilConfig, REFERENCE_CONFIG
from src.pupillometry.loader import MissingOculometryError, discover_recordings, recording_metadata


def calibration_split(data, include_pilot, max_recordings, seed):
    paths, skipped = [], []
    for path in discover_recordings(data, "CURATED"):
        if not include_pilot and path.parent.name in PILOT:
            continue
        try:
            recording_metadata(path)
        except MissingOculometryError as exc:
            skipped.append(dict(recording=path.stem, reason=str(exc)))
            continue
        paths.append(path)
        if max_recordings is not None and len(paths) >= max_recordings:
            break
    if not paths:
        raise ValueError("No selected eye recordings")
    participants = sorted({p.parent.name for p in paths})
    development, heldout = split_participants(participants, seed)
    return paths, skipped, participants, development, heldout


def evaluate_panel(paths, participants, candidates, config, n_jobs, summarizer):
    with parallel_config(backend="loky", inner_max_num_threads=1):
        blocks = Parallel(n_jobs=n_jobs)(
            delayed(evaluate_recording)(p, candidates, config)
            for p in paths if p.parent.name in participants)
    frame = pd.DataFrame(row for block in blocks for row in block)
    summary, people = summarizer(frame)
    return frame, summary, people


def save_panel(out, prefix, recordings, people, summary):
    for suffix, table in (("recordings", recordings), ("participants", people), ("summary", summary)):
        table.to_csv(out/f"{prefix}_{suffix}.csv", index=False)


def run_adaptive(data_dir, out_dir, *, n_jobs=3, seed=42, include_pilot=False,
                 max_recordings=None, min_retention=97., max_pulse_rejection=.1):
    return _run_calibration(data_dir, out_dir, joint=False, n_jobs=n_jobs, seed=seed,
                            include_pilot=include_pilot, max_recordings=max_recordings,
                            min_retention=min_retention, max_pulse_rejection=max_pulse_rejection)


def run(data_dir, out_dir, *, n_jobs=3, seed=42, include_pilot=False, max_recordings=None,
        min_retention=97., max_pulse_rejection=.1, margin_pp=.5, repeats=4000):
    return _run_calibration(data_dir, out_dir, joint=True, n_jobs=n_jobs, seed=seed,
                            include_pilot=include_pilot, max_recordings=max_recordings,
                            min_retention=min_retention, max_pulse_rejection=max_pulse_rejection,
                            margin_pp=margin_pp, repeats=repeats)


def _run_calibration(data_dir, out_dir, *, joint, n_jobs, seed, include_pilot, max_recordings,
                     min_retention, max_pulse_rejection, margin_pp=.5, repeats=4000):
    data, out = Path(data_dir).resolve(), Path(out_dir).resolve()
    if data == out or data in out.parents:
        raise ValueError("Output directory must be outside dataset")
    if n_jobs < 1 or (max_recordings is not None and max_recordings < 1) or repeats < 1000:
        raise ValueError("Need positive counts and >=1000 bootstrap replicates")
    if not 0 <= min_retention <= 100 or not 0 <= max_pulse_rejection <= 100:
        raise ValueError("Constraints must be percentages in [0,100]")
    if not np.isfinite(margin_pp) or margin_pp <= 0:
        raise ValueError("Need a finite positive noninferiority margin")
    paths, skipped, participants, development, heldout = calibration_split(
        data, include_pilot, max_recordings, seed)
    prefix = "joint" if joint else "adaptive"
    cfg = REFERENCE_CONFIG if joint else PupilConfig()
    common = list(COMMON) if joint else [("fixed", FIXED, None), ("quantile", QUANTILE, None)]
    mad_prefix = "mad5_" if joint else "mad_"
    grid = calibration_candidates() if joint else common + [(f"mad_{v:g}", MAD, v) for v in MULTIPLIERS]
    summarizer = summarize_joint if joint else summarize
    out.mkdir(parents=True, exist_ok=True)
    dev, dev_summary, dev_people = evaluate_panel(paths, development, grid, cfg, n_jobs, summarizer)
    selected, calibration = choose_multiplier(dev_summary, min_retention, max_pulse_rejection, mad_prefix)
    save_panel(out, f"{prefix}_development", dev, dev_people, dev_summary)
    calibration.to_csv(out/("joint_five_point_calibration.csv" if joint else "adaptive_calibration.csv"), index=False)
    if joint:
        candidates = common + ([("mad5", MAD5, selected)] if selected is not None else [])
        inference_files = ["joint_intervals.csv", "joint_paired_contrasts.csv", "joint_retention_tests.csv"]
    else:
        mad_candidate = (("mad_selected", MAD, selected) if selected is not None else
                         ("mad_default_reference", MAD, cfg.curvature_mad_multiplier))
        candidates = common + [mad_candidate]
        inference_files = ["adaptive_paired_differences.csv"]
    test_summary = None
    if heldout:
        test, test_summary, people = evaluate_panel(paths, heldout, candidates, cfg, n_jobs, summarizer)
        save_panel(out, f"{prefix}_heldout", test, people, test_summary)
        results = joint_inference(people, seed, repeats, margin_pp) if joint else [paired_differences(people, seed)]
        for name, rows in zip(inference_files, results, strict=True):
            pd.DataFrame(rows).to_csv(out/name, index=False)
    else:
        for name in [*(f"{prefix}_heldout_{tag}.csv" for tag in ("recordings", "participants", "summary")),
                     *inference_files]:
            (out/name).unlink(missing_ok=True)
    pd.DataFrame(dict(participant=participants,
                      split=["development" if p in development else "heldout" for p in participants])
                 ).to_csv(out/f"{prefix}_split.csv", index=False)
    pd.DataFrame(skipped, columns=["recording", "reason"] if joint else ["recording"]).to_csv(
        out/f"{prefix}_skipped.csv", index=False)
    meta = dict(seed=seed, development_participants=len(development), heldout_participants=len(heldout),
                recordings=len(paths), excluded_pilot=not include_pilot, split_is_retrospective=True,
                multiplier_grid=list(MULTIPLIERS), min_retention_pct=min_retention,
                max_pulse_rejection_pct=max_pulse_rejection)
    lines = [f"# {'Joint three/five-point curvature' if joint else 'Adaptive curvature experiment'}", "",
             f"Development participants: {len(development)}; held-out participants: {len(heldout)}.",
             f"Selected MAD multiplier: {selected if selected is not None else 'none feasible'}.",
             "The split is retrospective. Synthetic probes and jumps are not natural artifact labels."]
    if joint:
        meta.update(three_point_mad_multiplier=MAD_MULTIPLIER, selected_five_point_mad_multiplier=selected,
                    base_config=asdict(cfg), fixed_five_point_cutoff_status="same numerical 0.293 mm diagnostic, not calibrated for five",
                    five_point_fallback_status="same numerical fixed cutoff",
                    selection_objective="maximize development incremental spike detection",
                    bootstrap_repeats=repeats, retention_margin_pp=margin_pp, margin_status="exploratory",
                    heldout_candidates=[c[0] for c in candidates])
        lines += ["Five-point fixed threshold is an uncalibrated equal-mm diagnostic.",
                  "All variants share probe sites, baseline masking and participant split.",
                  "Intervals and tests compare five vs three within threshold policy."]
    else:
        meta.update(blink_mask_version=cfg.blink_mask_version, selected_mad_multiplier=selected,
                    heldout_mad_candidate=mad_candidate[0] if heldout else None,
                    heldout_mad_multiplier=mad_candidate[2] if heldout else None,
                    quantile=cfg.curvature_quantile, fixed_cutoff_mm=cfg.curvature_cutoff_mm,
                    min_scores=cfg.curvature_min_scores, timestamp_source="uniform BDF export estimate",
                    selection_objective="maximize development incremental spike-center detection")
        lines += ["All thresholds are per recording-eye except fixed control; no Gaussian model.",
                  "The original nine-method batch and fixed threshold are unchanged."]
    (out/f"{prefix}_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    columns = ["candidate", "retention_pct", "jump_coverage_pct", "spike_detection_pct", "pulse_rejection_pct"]
    if joint:
        columns.append("spike_neighbor_loss_pct")
    write_summary(out/f"{prefix}_report.md", lines[0][2:], "\n".join(lines[2:]),
                  test_summary[columns] if test_summary is not None else None)
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir",type=Path)
    parser.add_argument("out_dir",type=Path)
    parser.add_argument("--n-jobs",type=int,default=3)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--include-pilot",action="store_true")
    parser.add_argument("--max-recordings",type=int)
    parser.add_argument("--min-retention",type=float,default=97.)
    parser.add_argument("--max-pulse-rejection",type=float,default=.1)
    parser.add_argument("--margin-pp",type=float,default=.5)
    parser.add_argument("--repeats",type=int,default=4000)
    parser.add_argument("--adaptive-only", action="store_true",
                        help="Run the historical three-point calibration instead")
    args = vars(parser.parse_args())
    if args.pop("adaptive_only"):
        args.pop("margin_pp")
        args.pop("repeats")
        print(run_adaptive(**args))
    else:
        print(run(**args))
