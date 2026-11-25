"""Joint three/five-point curvature comparison with independent five-point calibration."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from threadpoolctl import threadpool_limits

from .adaptive_experiments import (
    FIXED, QUANTILE, MAD, FIXED5, QUANTILE5, MAD5, MULTIPLIERS,
    choose_multiplier, evaluate_recording, summarize,
)
from .curvature_experiments import split_participants
from ..data.loader import discover_recordings, recording_metadata, MissingOculometryError
from ..frozen_curvature import frozen_config, MAD_MULTIPLIER
from ..evaluation.uncertainty import curve_table, fixed_reference, retention_tests, holm
from ..validation.run import PILOT

COMMON = (("fixed", FIXED, None), ("quantile", QUANTILE, None),
          ("mad3", MAD, MAD_MULTIPLIER),
          ("fixed5", FIXED5, None), ("quantile5", QUANTILE5, None))
REFERENCES = {"fixed5":"fixed", "quantile5":"quantile", "mad5":"mad3"}


def calibration_candidates():
    return [*COMMON, *((f"mad5_{m:g}",MAD5,m) for m in MULTIPLIERS)]


def select_five(summary, min_retention=97., max_pulse_rejection=.1):
    """Use the original selection objective, only on five-point candidates."""
    grid = summary.loc[summary.candidate.str.startswith("mad5_")].copy()
    grid["candidate"] = grid.candidate.str.replace("mad5_","mad_",regex=False)
    multiplier, result = choose_multiplier(grid,min_retention,max_pulse_rejection)
    result["candidate"] = result.candidate.str.replace("mad_","mad5_",regex=False)
    return multiplier,result


def summarize_joint(frame):
    summary, people = summarize(frame)
    sums = frame.groupby(["participant","candidate"],as_index=False)[
        ["spike_neighbors_initially_retained","spike_neighbors_new_rejections",
         "score_eligible","observed_samples"]].sum()
    sums["spike_neighbor_loss_pct"] = (100*sums.spike_neighbors_new_rejections
                                      /sums.spike_neighbors_initially_retained.replace(0,np.nan))
    sums["score_eligible_pct"] = 100*sums.score_eligible/sums.observed_samples.replace(0,np.nan)
    metrics = ["spike_neighbor_loss_pct","score_eligible_pct"]
    people = people.merge(sums[["participant","candidate",*metrics]],
                          on=["participant","candidate"],validate="one_to_one")
    extra = people.groupby("candidate")[metrics].mean()
    for metric in metrics:
        extra[metric+"_n"] = people.groupby("candidate")[metric].count()
    summary = summary.merge(extra.reset_index(),on="candidate",validate="one_to_one")
    return summary, people


def joint_inference(people, seed=42, repeats=4000, margin=.5):
    """Pair equal threshold policies; separate from historical fixed-reference contrasts."""
    metrics = ["retention_pct","jump_coverage_pct","usable_windows_pct",
               "spike_detection_pct","step_detection_pct","step_affected_rejection_pct",
               "pulse_rejection_pct","pulse_total_rejection_pct","spike_initial_acceptance_pct",
               "residual_jumps_min","spike_neighbor_loss_pct","score_eligible_pct"]
    def reference(row):
        name = REFERENCES.get(row["candidate"])
        return {"candidate":name} if name is not None else None
    with threadpool_limits(limits=1):
        levels, contrasts = curve_table(people,["candidate"],metrics,"five_vs_three",
                                       np.random.default_rng(seed),repeats,reference)
    # Each policy comparison gets the same participant pairing and endpoints.
    # Re-adjust across all available policies rather than separately by pair.
    tests = []
    present = set(people.candidate)
    for candidate, ref in REFERENCES.items():
        if not {candidate,ref} <= present:
            continue
        pair = people[people.candidate.isin([candidate,ref])].copy()
        pair.loc[pair.candidate.eq(ref),"candidate"] = "fixed"
        result = retention_tests(pair,"five_vs_three",margin)[0]
        result["reference"] = ref
        tests.append(result)
    for endpoint in ("noninferiority","equivalence","joint"):
        for row,p in zip(tests,holm([r["p_"+endpoint] for r in tests]),strict=True):
            row["p_"+endpoint+"_holm"] = p
            row[endpoint+"_reject_null"] = bool(np.isfinite(p) and p<.05)
    return levels,contrasts,tests


def run(data_dir,out_dir,*,n_jobs=3,seed=42,include_pilot=False,max_recordings=None,
        min_retention=97.,max_pulse_rejection=.1,margin_pp=.5,repeats=4000):
    data,out = Path(data_dir).resolve(),Path(out_dir).resolve()
    if data == out or data in out.parents:
        raise ValueError("Output directory must be outside the dataset")
    if n_jobs<1 or (max_recordings is not None and max_recordings<1) or repeats<1000:
        raise ValueError("Need positive counts and >=1000 bootstrap replicates")
    if not 0<=min_retention<=100 or not 0<=max_pulse_rejection<=100:
        raise ValueError("Constraints must be percentages")
    if not np.isfinite(margin_pp) or margin_pp<=0:
        raise ValueError("Need a finite positive noninferiority margin")
    paths,skipped = [],[]
    for p in discover_recordings(data,"CURATED"):
        if not include_pilot and p.parent.name in PILOT:
            continue
        try:
            recording_metadata(p)
        except MissingOculometryError as exc:
            skipped.append(dict(recording=p.stem,reason=str(exc)))
            continue
        paths.append(p)
        if max_recordings is not None and len(paths)>=max_recordings:
            break
    if not paths:
        raise ValueError("No selected eye recordings")
    participants = sorted({p.parent.name for p in paths})
    development,heldout = split_participants(participants,seed)
    cfg = frozen_config()
    def evaluate(selected_paths,candidates):
        with parallel_config(backend="loky",inner_max_num_threads=1):
            blocks = Parallel(n_jobs=n_jobs)(delayed(evaluate_recording)(p,candidates,cfg)
                                              for p in selected_paths)
        return pd.DataFrame([row for block in blocks for row in block])
    out.mkdir(parents=True,exist_ok=True)
    dev = evaluate([p for p in paths if p.parent.name in development],calibration_candidates())
    dev_summary,dev_people = summarize_joint(dev)
    selected,calibration = select_five(dev_summary,min_retention,max_pulse_rejection)
    dev.to_csv(out/"joint_development_recordings.csv",index=False)
    dev_people.to_csv(out/"joint_development_participants.csv",index=False)
    dev_summary.to_csv(out/"joint_development_summary.csv",index=False)
    calibration.to_csv(out/"joint_five_point_calibration.csv",index=False)
    candidates = [*COMMON, *(([("mad5",MAD5,selected)]) if selected is not None else [])]
    test_summary = None
    test_files = ("joint_heldout_recordings.csv","joint_heldout_participants.csv",
                  "joint_heldout_summary.csv","joint_intervals.csv","joint_paired_contrasts.csv",
                  "joint_retention_tests.csv")
    if heldout:
        test = evaluate([p for p in paths if p.parent.name in heldout],candidates)
        test_summary,people = summarize_joint(test)
        levels,contrasts,tests = joint_inference(people,seed,repeats,margin_pp)
        for name,table in zip(test_files,(test,people,test_summary,pd.DataFrame(levels),
                                        pd.DataFrame(contrasts),pd.DataFrame(tests)),strict=True):
            table.to_csv(out/name,index=False)
    else:
        for name in test_files:
            (out/name).unlink(missing_ok=True)
    pd.DataFrame([dict(participant=p,split="development" if p in development else "heldout")
                  for p in participants]).to_csv(out/"joint_split.csv",index=False)
    pd.DataFrame(skipped,columns=["recording","reason"]).to_csv(out/"joint_skipped.csv",index=False)
    meta = dict(seed=seed,development_participants=len(development),heldout_participants=len(heldout),
                recordings=len(paths),excluded_pilot=not include_pilot,split_is_retrospective=True,
                three_point_mad_multiplier=MAD_MULTIPLIER,selected_five_point_mad_multiplier=selected,
                base_config=asdict(cfg),multiplier_grid=list(MULTIPLIERS),
                fixed_five_point_cutoff_status="same numerical 0.293 mm diagnostic, not calibrated for five",
                five_point_fallback_status="same numerical fixed cutoff",
                selection_objective="maximize development incremental spike detection",
                min_retention_pct=min_retention,max_pulse_rejection_pct=max_pulse_rejection,
                bootstrap_repeats=repeats,retention_margin_pp=margin_pp,
                margin_status="exploratory",heldout_candidates=[c[0] for c in candidates])
    (out/"joint_metadata.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
    lines = ["# Joint three/five-point curvature", "",
             f"Development: {len(development)}; held-out: {len(heldout)}.",
             f"Three-point MAD multiplier: {MAD_MULTIPLIER:g}; five-point selected multiplier: {selected}.",
             "Five-point fixed threshold is an uncalibrated equal-mm diagnostic.",
             "All variants share probe sites, baseline masking and participant split.",
             "The comparison is retrospective; synthetic probes and jumps are not natural artifact labels.",
             "Intervals and tests compare five vs three within threshold policy.", ""]
    if test_summary is not None:
        lines += ["| Candidate | Retention % | Jump coverage % | Spike detection % | Pulse loss % | Neighbor loss % |",
                  "| --- | ---: | ---: | ---: | ---: | ---: |"]
        for r in test_summary.itertuples():
            lines.append(f"| {r.candidate} | {r.retention_pct:.3f} | {r.jump_coverage_pct:.3f} | "
                         f"{r.spike_detection_pct:.3f} | {r.pulse_rejection_pct:.4f} | "
                         f"{r.spike_neighbor_loss_pct:.3f} |")
    (out/"joint_report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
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
    print(run(**vars(parser.parse_args())))


if __name__ == "__main__":
    main()
