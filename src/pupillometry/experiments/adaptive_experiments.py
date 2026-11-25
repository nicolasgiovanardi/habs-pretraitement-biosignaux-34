"""Calibrate and evaluate recording-eye adaptive curvature without Gaussianity."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config

from ..config import EYES, PupilConfig
from ..data.loader import (discover_recordings,
                          recording_metadata, MissingOculometryError)
from ..evaluation.artefact_reduction import discontinuities, jump_coverage
from ..evaluation.pillars import window_availability
from ..processing.masking import artefact_mask
from ..processing.robust import (adaptive_curvature_threshold, curvature_error,
                                five_point_curvature_error,
                                speed, speed_threshold)
from .curvature_experiments import load_curvature_recording, split_participants
from ..validation.run import PILOT

FIXED = "mask_curvature"
QUANTILE = "mask_curvature_quantile"
MAD = "mask_curvature_mad"
FIXED5 = "mask_curvature5"
QUANTILE5 = "mask_curvature5_quantile"
MAD5 = "mask_curvature5_mad"
MULTIPLIERS = (2., 3., 4., 6., 8., 12., 16., 24., 32.)
COUNT_PAIRS = {
    "retention_pct": ("retained_samples", "observed_samples"),
    "jump_coverage_pct": ("covered_jumps", "raw_jumps"),
    "usable_windows_pct": ("usable_windows", "total_windows"),
    "spike_detection_pct": ("spike_new_centers", "spike_events"),
    "step_detection_pct": ("step_new_events", "step_events"),
    "step_affected_rejection_pct": ("step_new_samples", "step_samples"),
    "pulse_rejection_pct": ("pulse_new_rejections", "pulse_initially_retained"),
    "pulse_total_rejection_pct": ("pulse_total_rejections", "pulse_samples"),
    "spike_initial_acceptance_pct": ("spike_initially_retained", "spike_events"),
}


def snapshot(t, x, config):
    invalid = artefact_mask(t, x, config)
    score = curvature_error(t, np.where(invalid, np.nan, x))
    return invalid, score


def decision(state, method, config):
    invalid, score = state
    threshold, status = (config.curvature_cutoff_mm, "fixed") if method in (FIXED, FIXED5) else (
        adaptive_curvature_threshold(score, method, config))
    return invalid | (score > threshold), threshold, status


def probe_sites(t, x, state, config, max_sites=8):
    """Common disjoint proxy-clean sites; never select by an adaptive candidate."""
    invalid, score = state
    dt = float(np.median(np.diff(t)))
    radius = max(3, int(round(1/dt)))
    guard = radius + max(2, int(round(.1/dt)))
    safe = (~invalid & np.isfinite(score) & (score <= config.curvature_cutoff_mm)
            & (x >= config.diameter_min_mm+1.) & (x <= config.diameter_max_mm-1.))
    sites = [c for c in range(guard+1, len(t)-guard-1, 2*guard+1)
             if safe[c-guard:c+guard+1].all()]
    if len(sites) > max_sites:
        sites = [sites[i] for i in np.linspace(0, len(sites)-1, max_sites).astype(int)]
    return sites


def probe_inputs(t, x, sites):
    """Separate full-trace perturbations, same centers across all candidates."""
    dt = float(np.median(np.diff(t)))
    radius = max(3, int(round(1/dt)))
    width = max(2, int(round(.1/dt)))
    spike, step, pulse = x.copy(), x.copy(), x.copy()
    step_spans = []
    pulse_ids = []
    for j, c in enumerate(sites):
        amplitude = (.5, 1.)[j%2] * (-1 if (j//2)%2 else 1)
        spike[c] += amplitude
        lo, hi = c-width//2, c-width//2+width
        step[lo:hi] += amplitude
        step_spans.append((lo, hi))
        ids = np.arange(c-radius, c+radius+1)
        wave = .25*np.cos(np.clip((t[ids]-t[c]), -1., 1.)*np.pi/2)**2
        pulse[ids] += wave
        pulse_ids.extend(ids[wave > 1e-12])
    return spike, step, pulse, step_spans, np.array(pulse_ids, dtype=int)


def evaluate_eye(t, x, config, candidates):
    base = snapshot(t, x, config)
    sites = probe_sites(t, x, base, config)
    spike, step, pulse, spans, pulse_ids = probe_inputs(t, x, sites)
    states = [snapshot(t, z, config) for z in (spike, step, pulse)] if sites else []
    # Same masks and probe sites; the five-point stencil requires five finite
    # observations, not merely a finite triple. Compute it once per input.
    need5 = any(m in (FIXED5, QUANTILE5, MAD5) for _,m,_ in candidates)
    def wider(state, values):
        invalid = state[0]
        return invalid, five_point_curvature_error(t, np.where(invalid,np.nan,values))
    base5 = wider(base,x) if need5 else None
    states5 = [wider(s,z) for s,z in zip(states,(spike,step,pulse))] if need5 else []
    centers = np.asarray(sites,dtype=int)
    neighbors = np.array(sorted({c+j for c in sites for j in (-2,-1,1,2)}
                                - set(sites)),dtype=int)
    raw_threshold = speed_threshold(speed(t, x), config.speed_mad_multiplier)
    observed = np.isfinite(x)
    rows = []
    for name, method, multiplier in candidates:
        is5 = method in (FIXED5, QUANTILE5, MAD5)
        cfg = config
        if multiplier is not None:
            cfg = (replace(config, curvature5_mad_multiplier=multiplier) if is5
                   else replace(config, curvature_mad_multiplier=multiplier))
        local_base, local_states = (base5,states5) if is5 else (base,states)
        before, threshold, status = decision(local_base, method, cfg)
        output = np.where(before, np.nan, x)
        total, covered, _ = jump_coverage(t, x, raw_threshold, before)
        residual = discontinuities(t, output, raw_threshold)
        available = window_availability(t, np.isfinite(output))
        row = dict(candidate=name, method=method, multiplier=multiplier,
                   threshold_mm=threshold, threshold_status=status,
                   window_points=5 if is5 else 3,
                   score_eligible=int(np.isfinite(local_base[1]).sum()),
                   observed_samples=int(observed.sum()),
                   retained_samples=int(np.isfinite(output).sum()),
                   raw_jumps=total, covered_jumps=covered,
                   residual_count=residual["residual_discontinuities"],
                   residual_exposure_s=(residual["evaluated_pair_duration_s"]
                                        if np.isfinite(residual["residual_discontinuities"])
                                        else np.nan),
                   usable_windows=available["usable_2s_windows"],
                   total_windows=available["total_2s_windows"],
                   spike_events=len(sites), spike_initially_retained=0, spike_new_centers=0,
                   step_events=len(sites), step_new_events=0, step_samples=0, step_new_samples=0,
                   pulse_samples=len(pulse_ids), pulse_initially_retained=0,
                   pulse_new_rejections=0, pulse_total_rejections=0,
                   spike_neighbor_samples=len(neighbors), spike_neighbors_initially_retained=0,
                   spike_neighbors_new_rejections=0)
        if sites:
            spike_mask, step_mask, pulse_mask = [decision(s, method, cfg)[0] for s in local_states]
            spike_new = spike_mask & ~before
            step_new = step_mask & ~before
            row.update(spike_initially_retained=int((~before[centers]).sum()),
                       spike_new_centers=int(spike_new[centers].sum()),
                       spike_neighbors_initially_retained=int((~before[neighbors]).sum()),
                       spike_neighbors_new_rejections=int(spike_new[neighbors].sum()),
                       step_new_events=sum(bool(step_new[a:b].any()) for a,b in spans),
                       step_samples=sum(b-a for a,b in spans),
                       step_new_samples=sum(int(step_new[a:b].sum()) for a,b in spans),
                       pulse_initially_retained=int((~before[pulse_ids]).sum()),
                       pulse_new_rejections=int((pulse_mask & ~before)[pulse_ids].sum()),
                       pulse_total_rejections=int(pulse_mask[pulse_ids].sum()))
        rows.append(row)
    return rows


def evaluate_recording(path, candidates, config):
    rec = load_curvature_recording(path)
    t = rec.samples.time_s.to_numpy(float)
    rows = []
    for eye in EYES:
        x = rec.samples[f"pupildiameter_{eye}"].to_numpy(float)
        rows.extend(dict(participant=rec.participant, recording=path.stem,
                         task=rec.task, eye=eye, **r)
                    for r in evaluate_eye(t, x, config, candidates))
    return rows


def participant_metrics(frame):
    counts = sorted({c for pair in COUNT_PAIRS.values() for c in pair}
                    | {"residual_count", "residual_exposure_s"})
    result = frame.groupby(["participant", "candidate"], as_index=False)[counts].sum(min_count=1)
    for metric, (num, denom) in COUNT_PAIRS.items():
        result[metric] = 100*result[num]/result[denom].replace(0, np.nan)
    result["residual_jumps_min"] = 60*result.residual_count/result.residual_exposure_s.replace(0, np.nan)
    return result


def summarize(frame):
    people = participant_metrics(frame)
    metrics = [*COUNT_PAIRS, "residual_jumps_min"]
    summary = people.groupby("candidate")[metrics].mean()
    for metric in metrics:
        summary[metric+"_n"] = people.groupby("candidate")[metric].count()
    summary["participants"] = people.groupby("candidate").participant.nunique()
    summary["median_threshold_mm"] = frame.groupby("candidate").threshold_mm.median()
    summary["fallback_recording_eyes"] = frame.assign(
        fallback=~frame.threshold_status.isin(["fixed", "adaptive"])).groupby("candidate").fallback.sum()
    return summary.reset_index(), people


def choose_multiplier(summary, min_retention=97., max_pulse_rejection=.1):
    """Maximize incremental spike detection subject to declared constraints."""
    mad = summary[summary.candidate.str.startswith("mad_")].copy()
    mad["multiplier"] = mad.candidate.str.removeprefix("mad_").astype(float)
    mad["feasible"] = ((mad.retention_pct >= min_retention)
                       & (mad.pulse_rejection_pct <= max_pulse_rejection)
                       & mad.spike_detection_pct.notna()
                       & mad.pulse_rejection_pct.notna())
    feasible = mad[mad.feasible].sort_values(
        ["spike_detection_pct", "jump_coverage_pct", "multiplier"],
        ascending=[False, False, False])
    return (float(feasible.multiplier.iloc[0]) if len(feasible) else None), mad


def paired_differences(people, seed=42, repeats=4000):
    metrics = ("retention_pct", "jump_coverage_pct", "usable_windows_pct",
               "pulse_rejection_pct", "spike_detection_pct", "residual_jumps_min")
    rng = np.random.default_rng(seed)
    rows = []
    for metric in metrics:
        wide = people.pivot(index="participant", columns="candidate", values=metric)
        for candidate in wide.columns:
            if candidate == "fixed":
                continue
            delta = (wide[candidate]-wide["fixed"]).dropna().to_numpy()
            n = len(delta)
            ci = (np.quantile(delta[rng.integers(0,n,size=(repeats,n))].mean(axis=1), [.025,.975])
                  if n > 1 else [np.nan,np.nan])
            rows.append(dict(candidate=candidate, metric=metric, paired_participants=n,
                             mean_difference=float(delta.mean()) if n else np.nan,
                             ci_low=ci[0], ci_high=ci[1]))
    return rows


def run(data_dir, out_dir, *, n_jobs=3, seed=42, include_pilot=False,
        max_recordings=None, min_retention=97., max_pulse_rejection=.1):
    data, out = Path(data_dir).resolve(), Path(out_dir).resolve()
    if data == out or data in out.parents:
        raise ValueError("Output directory must be outside dataset")
    if n_jobs < 1 or (max_recordings is not None and max_recordings < 1):
        raise ValueError("Need positive job and recording counts")
    if not 0 <= min_retention <= 100 or not 0 <= max_pulse_rejection <= 100:
        raise ValueError("Constraints must be percentages in [0,100]")
    paths, skipped = [], []
    for path in discover_recordings(data, "CURATED"):
        if not include_pilot and path.parent.name in PILOT:
            continue
        try:
            recording_metadata(path)
        except MissingOculometryError:
            skipped.append(path.stem)
            continue
        paths.append(path)
        if max_recordings is not None and len(paths) >= max_recordings:
            break
    if not paths:
        raise ValueError("No selected eye recordings")
    participants = sorted({p.parent.name for p in paths})
    development, heldout = split_participants(participants, seed)
    common = [("fixed", FIXED, None), ("quantile", QUANTILE, None)]
    grid = common + [(f"mad_{v:g}", MAD, v) for v in MULTIPLIERS]
    cfg = PupilConfig()

    def evaluate(paths, candidates):
        with parallel_config(backend="loky", inner_max_num_threads=1):
            blocks = Parallel(n_jobs=n_jobs)(delayed(evaluate_recording)(p,candidates,cfg)
                                              for p in paths)
        return pd.DataFrame([r for block in blocks for r in block])

    out.mkdir(parents=True, exist_ok=True)
    dev = evaluate([p for p in paths if p.parent.name in development], grid)
    dev_summary, dev_people = summarize(dev)
    selected, calibration = choose_multiplier(dev_summary, min_retention, max_pulse_rejection)
    dev.to_csv(out/"adaptive_development_recordings.csv", index=False)
    dev_people.to_csv(out/"adaptive_development_participants.csv", index=False)
    dev_summary.to_csv(out/"adaptive_development_summary.csv", index=False)
    calibration.to_csv(out/"adaptive_calibration.csv", index=False)
    mad_candidate = (("mad_selected", MAD, selected) if selected is not None else
                     ("mad_default_reference", MAD, cfg.curvature_mad_multiplier))
    candidates = [*common, mad_candidate]
    test_summary = None
    if heldout:
        test = evaluate([p for p in paths if p.parent.name in heldout], candidates)
        test_summary, test_people = summarize(test)
        test.to_csv(out/"adaptive_heldout_recordings.csv", index=False)
        test_people.to_csv(out/"adaptive_heldout_participants.csv", index=False)
        test_summary.to_csv(out/"adaptive_heldout_summary.csv", index=False)
        pd.DataFrame(paired_differences(test_people, seed)).to_csv(out/"adaptive_paired_differences.csv", index=False)
    else:
        # Do not leave stale held-out results from a previous execution.
        for name in ("adaptive_heldout_recordings.csv", "adaptive_heldout_participants.csv",
                     "adaptive_heldout_summary.csv", "adaptive_paired_differences.csv"):
            (out/name).unlink(missing_ok=True)
    pd.DataFrame([dict(participant=p, split="development" if p in development else "heldout")
                  for p in participants]).to_csv(out/"adaptive_split.csv", index=False)
    pd.DataFrame({"recording": skipped}).to_csv(out/"adaptive_skipped.csv", index=False)
    metadata = dict(blink_mask_version=cfg.blink_mask_version, seed=seed, development_participants=len(development), heldout_participants=len(heldout),
                    recordings=len(paths), excluded_pilot=not include_pilot, selected_mad_multiplier=selected,
                    heldout_mad_candidate=mad_candidate[0] if heldout else None,
                    heldout_mad_multiplier=mad_candidate[2] if heldout else None,
                    quantile=cfg.curvature_quantile, fixed_cutoff_mm=cfg.curvature_cutoff_mm,
                    min_scores=cfg.curvature_min_scores, multiplier_grid=list(MULTIPLIERS),
                    min_retention_pct=min_retention, max_pulse_rejection_pct=max_pulse_rejection,
                    timestamp_source="uniform BDF export estimate",
                    split_is_retrospective=True, selection_objective="maximize development incremental spike-center detection")
    (out/"adaptive_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    lines = ["# Adaptive curvature experiment", "",
             f"Development participants: {len(development)}; held-out participants: {len(heldout)}.",
             f"Selected MAD multiplier: {selected if selected is not None else 'none feasible'}.",
             "All thresholds are per recording-eye except fixed control; no Gaussian model.",
             "The split is retrospective because the cohort was previously examined.",
             "Synthetic probes are not physiological or natural artifact ground truth.",
             "The original nine-method batch and fixed threshold are unchanged.", ""]
    if test_summary is not None:
        lines += ["| Candidate | Retention % | Jump coverage % | Spike detection % | Pulse loss % |",
                  "| --- | ---: | ---: | ---: | ---: |"]
        for r in test_summary.itertuples():
            lines.append(f"| {r.candidate} | {r.retention_pct:.3f} | {r.jump_coverage_pct:.3f} | "
                         f"{r.spike_detection_pct:.3f} | {r.pulse_rejection_pct:.4f} |")
    (out/"adaptive_report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--n-jobs", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--include-pilot", action="store_true")
    parser.add_argument("--max-recordings", type=int)
    parser.add_argument("--min-retention", type=float, default=97.)
    parser.add_argument("--max-pulse-rejection", type=float, default=.1)
    print(run(**vars(parser.parse_args())))


if __name__ == "__main__":
    main()
