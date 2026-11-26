"""Paired robustness of frozen three/five-point operating policies on held-out eyes."""
import argparse
import json
import numpy as np
import pandas as pd
import zlib
from collections import defaultdict
from dataclasses import replace
from joblib import Parallel, delayed, parallel_config
from pathlib import Path
from src.evaluation.reporting import write_summary
from src.experiments.ablation.common import (
    AMPLITUDES_MM, BLOCK_GAPS_S, DURATIONS_S, MISSING_FRACTIONS, NOISE_FRACTIONS, TARGET_RATES_HZ,
)
from src.experiments.robustness.policies import (
    noise_rows,
)
from src.experiments.robustness.probes import (
    artifact_rows, sampling_rows,
)
from src.experiments.robustness.summary import KEYS, inference
from src.pupillometry.config import EYES, REFERENCE_CONFIG
from src.pupillometry.loader import (
    MissingOculometryError, discover_recordings, load_pupil_recording, recording_metadata,
)
from src.pupillometry.masking import artefact_mask
from threadpoolctl import threadpool_limits


def participant_block(participant,paths,config,replicates,seed):
    rows = {k:[] for k in KEYS}
    for path in paths:
        rec = load_pupil_recording(path)
        t = rec.samples.time_s.to_numpy(float)
        for eye in EYES:
            x = rec.samples[f"pupildiameter_{eye}"].to_numpy(float)
            valid = np.isfinite(x)&~artefact_mask(t,x,config)
            local_seed = (seed+zlib.crc32(f"{participant}/{path.stem}/{eye}".encode()))%(2**32)
            rows["noise_missingness"].extend(noise_rows(t,x,valid,config,np.random.default_rng(local_seed),replicates))
            rows["amplitude_duration"].extend(artifact_rows(t,x,valid,config))
            rows["sampling_rate"].extend(sampling_rows(t,x,valid,config))
    # Pool recording-eye counts locally before returning to the parent process.
    result = {}
    for kind,records in rows.items():
        frame = pd.DataFrame(records)
        if not frame.empty:
            frame = frame.groupby(KEYS[kind],as_index=False).sum(numeric_only=True)
            frame.insert(0,"participant",participant)
        result[kind] = frame
    return result


def run(data_dir,out_dir,*,joint_dir,n_jobs=3,seed=42,replicates=3,repeats=4000):
    data,out,joint = (Path(p).resolve() for p in (data_dir,out_dir,joint_dir))
    if out==data or data in out.parents or out==joint or joint in out.parents:
        raise ValueError("Use a distinct output directory outside dataset and calibration results")
    if n_jobs<1 or replicates<1 or repeats<1000:
        raise ValueError("Need positive jobs/replicates and at least 1000 bootstrap replicates")
    meta = json.loads((joint/"joint_metadata.json").read_text(encoding="utf-8"))
    split = pd.read_csv(joint/"joint_split.csv",dtype={"participant":str})
    if (split.participant.duplicated().any() or not split.split.isin(["development","heldout"]).all()
            or meta["seed"]!=seed):
        raise ValueError("Invalid calibration split or mismatched seed")
    heldout = set(split.loc[split.split.eq("heldout"),"participant"])
    if not heldout:
        raise ValueError("No held-out participants in joint calibration")
    if meta.get("base_config", {}).get("blink_mask_version") != REFERENCE_CONFIG.blink_mask_version:
        raise ValueError("Joint calibration used a different or unversioned blink mask; rerun joint calibration")
    multiplier = meta["selected_five_point_mad_multiplier"]
    config = replace(REFERENCE_CONFIG,curvature5_mad_multiplier=multiplier)
    by_person = defaultdict(list)
    skipped = []
    for path in discover_recordings(data,"CURATED"):
        if path.parent.name not in heldout:
            continue
        try:
            recording_metadata(path)
        except MissingOculometryError:
            skipped.append(path.stem)
            continue
        by_person[path.parent.name].append(path)
    if set(by_person)!=heldout:
        raise ValueError("Dataset does not contain all calibrated held-out participants")
    # Joint runner records the exact evaluated recording-eye inventory; use it
    # to avoid silently extending a truncated calibration run or changed panel.
    inventory = pd.read_csv(joint/"joint_heldout_recordings.csv",
                            usecols=["participant","recording"],dtype=str).drop_duplicates()
    expected = set(map(tuple,inventory[["participant","recording"]].to_numpy()))
    actual = {(p,path.stem) for p,paths in by_person.items() for path in paths}
    if not expected<=actual or {p for p,_ in expected}!=heldout:
        raise ValueError("Held-out recording inventory differs from joint evaluation")
    by_person = {p:[path for path in paths if (p,path.stem) in expected]
                 for p,paths in by_person.items()}
    out.mkdir(parents=True,exist_ok=True)
    with parallel_config(backend="loky",inner_max_num_threads=1):
        blocks = Parallel(n_jobs=n_jobs)(delayed(participant_block)(p,sorted(paths),config,replicates,seed)
                                        for p,paths in sorted(by_person.items()))
    rng = np.random.default_rng(seed)
    levels,contrasts = [],[]
    sizes = {}
    with threadpool_limits(limits=1):
        for kind in KEYS:
            parts = [b[kind] for b in blocks if not b[kind].empty]
            if not parts:
                sizes[kind] = 0
                continue
            frame = pd.concat(parts,ignore_index=True)
            frame.to_csv(out/f"{kind}_counts.csv",index=False)
            people,a,b = inference(frame,kind,rng,repeats)
            people.to_csv(out/f"{kind}_participants.csv",index=False)
            sizes[kind] = int(people.participant.nunique())
            levels.extend(a)
            contrasts.extend(b)
    pd.DataFrame(levels).to_csv(out/"robustness_intervals.csv",index=False)
    pd.DataFrame(contrasts).to_csv(out/"robustness_paired_contrasts.csv",index=False)
    pd.DataFrame({"recording":skipped}).to_csv(out/"robustness_skipped.csv",index=False)
    result = dict(participants=len(by_person),recordings=sum(map(len,by_person.values())),
                  participants_by_experiment=sizes,seed=seed,replicates=replicates,
                  bootstrap_repeats=repeats,selected_five_point_mad_multiplier=multiplier,
                  five_point_mad_included=multiplier is not None,
                  three_point_mad_multiplier=config.curvature_mad_multiplier,
                  quantile=config.curvature_quantile,fixed_cutoff_mm=config.curvature_cutoff_mm,
                  rates_hz=list(TARGET_RATES_HZ),amplitudes_mm=list(AMPLITUDES_MM),
                  durations_s=list(DURATIONS_S),noise_fractions=list(NOISE_FRACTIONS),
                  missing_fractions=list(MISSING_FRACTIONS),block_gaps_s=list(BLOCK_GAPS_S),
                  split_is_retrospective=True,calibration_directory=str(joint),
                  blink_mask_version=config.blink_mask_version,
                  mask_policy="frozen common mask; adaptive thresholds recomputed after perturbation",
                  sampling_policy="anti-aliased downsampling of valid runs; inject after resampling",
                  level_rows=len(levels),contrast_rows=len(contrasts))
    (out/"robustness_metadata.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    write_summary(out/"robustness_report.md", "Three/five-point robustness",
                  f"Held-out participants: {len(by_person)}; recordings: {result['recordings']}; five-point MAD multiplier: {multiplier}. "
                  "Shared perturbations; frozen common mask; no retuning. Bootstrap contrasts are five minus three within policy, "
                  "with Holm correction. Artifacts are injected after resampling. Impulse duration 0 means one sample. "
                  "The experiment isolates curvature, not natural artifact detection or the full pipeline.",
                  pd.Series(sizes, name="participants_with_trials").rename_axis("experiment").reset_index())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir",type=Path)
    parser.add_argument("out_dir",type=Path)
    parser.add_argument("--joint-dir",type=Path,required=True)
    parser.add_argument("--n-jobs",type=int,default=3)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--replicates",type=int,default=3)
    parser.add_argument("--repeats",type=int,default=4000)
    print(run(**vars(parser.parse_args())))
