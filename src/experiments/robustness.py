"""Paired robustness of frozen three/five-point operating policies on held-out eyes."""
import argparse
from collections import defaultdict
from dataclasses import replace
from fractions import Fraction
import json
from pathlib import Path
import zlib

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from scipy.signal import resample_poly
from threadpoolctl import threadpool_limits

from src.experiments.calibration import FIXED, MAD, QUANTILE, FIXED5, MAD5, QUANTILE5
from src.experiments.ablation import AMPLITUDES_MM, DURATIONS_S, TARGET_RATES_HZ, NOISE_FRACTIONS, MISSING_FRACTIONS, BLOCK_GAPS_S, _select_sites
from src.pupillometry.config import EYES
from src.pupillometry.loader import discover_recordings, recording_metadata, load_pupil_recording, MissingOculometryError
from src.pupillometry.config import REFERENCE_CONFIG
from src.pupillometry.masking import artefact_mask, contiguous_runs
from src.pupillometry.curvature import curvature_error, local_linear_loo_score, adaptive_curvature_threshold
from src.evaluation.uncertainty import curve_table, ratio_people, fixed_reference


def policies(config, scaled=False):
    """No substitution of the three-point MAD multiplier for five-point MAD."""
    result = ["fixed","quantile","mad"]
    if scaled:
        result.insert(1,"dt_squared")
    return [(points,policy) for points in (3,5) for policy in result
            if not (points==5 and policy=="mad" and config.curvature5_mad_multiplier is None)]


def score(t,x,points):
    return curvature_error(t,x) if points==3 else local_linear_loo_score(t,x)


def flags(values,points,policy,config,scale=1.):
    if policy in ("fixed","dt_squared"):
        threshold = config.curvature_cutoff_mm*(scale if policy=="dt_squared" else 1.)
        status = "fixed"
    else:
        method = {(3,"mad"):MAD,(3,"quantile"):QUANTILE,
                  (5,"mad"):MAD5,(5,"quantile"):QUANTILE5}[points,policy]
        threshold,status = adaptive_curvature_threshold(values,method,config)
    return np.isfinite(values)&(values>threshold),status not in ("adaptive","fixed")


def condition_counts(available,original_valid,scores,rejected):
    return dict(original_valid=int(original_valid.sum()),available=int(available.sum()),
                missing=int((original_valid&~available).sum()),
                eligible=int(np.isfinite(scores).sum()),rejected=int(rejected.sum()),
                retained=int((available&~rejected).sum()))


def perturbations(t,x,valid,rng,replicates):
    """Identical perturbation realization for every method; mask is frozen."""
    sd = np.std(x[valid]) if valid.any() else 0.
    ids = np.flatnonzero(valid)
    runs = list(contiguous_runs(valid))
    for rep in range(replicates):
        noise = rng.normal(size=len(ids))
        for level in NOISE_FRACTIONS:
            y = x.copy()
            y[ids] += level*sd*noise
            yield "gaussian_noise",level,rep,valid,y,True
        order = rng.permutation(ids)
        for level in (0.,*MISSING_FRACTIONS):
            available = valid.copy()
            available[order[:int(round(level*len(ids)))]] = False
            yield "random_missingness",level,rep,available,x,True
        # Each positive block level gets one randomly placed contiguous gap.
        for level in (0.,*BLOCK_GAPS_S):
            available = valid.copy()
            width = int(round(level/np.median(np.diff(t))))
            possible = [(a,b) for a,b in runs if b-a>=width] if width>0 else []
            if possible:
                a,b = possible[int(rng.integers(len(possible)))]
                lo = int(rng.integers(a,b-width+1))
                available[lo:lo+width] = False
            applied = level==0 or bool(possible)
            yield "contiguous_gap",level,rep,available,x,applied


def noise_rows(t,x,valid,config,rng,replicates):
    rows = []
    for kind,level,rep,available,y,applied in perturbations(t,x,valid,rng,replicates):
        if not applied:
            # Do not treat a failed gap injection as a successful robustness trial.
            continue
        values = np.where(available,y,np.nan)
        for points in (3,5):
            s = score(t,values,points)
            for p,policy in policies(config):
                if p!=points:
                    continue
                rejected,fallback = flags(s,points,policy,config)
                rows.append(dict(perturbation=kind,level=level,replicate=rep,points=points,
                                 policy=policy,fallbacks=int(fallback),trials=1,
                                 **condition_counts(available,valid,s,rejected)))
    return rows


def updated_score(t,altered,baseline,spans,points):
    """Exact local recomputation: outside the stencil footprint the score is unchanged."""
    out = baseline.copy()
    radius = points//2
    n = len(t)
    for _,lo,hi in spans:
        a,b = max(0,lo-radius),min(n,hi+radius)
        left,right = max(0,a-radius),min(n,b+radius)
        local = score(t[left:right],altered[left:right],points)
        out[a:b] = local[a-left:b-left]
    return out


def artifact_rows(t,x,valid,config):
    """Full old morphology grid, with adaptive threshold recomputed on each trace."""
    dt = float(np.median(np.diff(t)))
    y = np.where(valid,x,np.nan)
    baseline = {p:score(t,y,p) for p in (3,5)}
    sites = _select_sites(t,valid,baseline[3],config.curvature_cutoff_mm,4)
    # On very low sampling rates the stencil/flank must still fit disjointly.
    if not sites:
        return []
    flank = max(2,int(round(.1/dt)))
    methods = policies(config)
    before = {(p,k):flags(baseline[p],p,k,config)[0] for p,k in methods}
    conditions = [(shape,a,d) for a in AMPLITUDES_MM for d in DURATIONS_S
                  for shape in ("step","ramp","oscillation")]
    conditions += [("impulse",a,0.) for a in AMPLITUDES_MM]
    rows = []
    for shape,amplitude,duration in conditions:
        width = 1 if shape=="impulse" else max(2,int(round(duration/dt)))
        spans = [(c,c-width//2,c-width//2+width) for c in sites]
        for sign in (-1,1):
            altered = y.copy()
            for _,a,b in spans:
                wave = (np.linspace(0,1,b-a) if shape=="ramp" else
                        np.sin(np.linspace(0,2*np.pi,b-a)) if shape=="oscillation" else 1.)
                altered[a:b] += sign*amplitude*wave
            for points in (3,5):
                s = updated_score(t,altered,baseline[points],spans,points)
                for p,policy in methods:
                    if p!=points:
                        continue
                    rejected,fallback = flags(s,points,policy,config)
                    old = before[p,policy]
                    newly = rejected&~old
                    events = len(spans)
                    detected = center = affected = affected_new = neighbors = neighbor_new = 0
                    affected_initial = neighbor_initial = 0
                    for c,a,b in spans:
                        left,right = max(0,a-flank),min(len(t),b+flank)
                        detected += int(newly[left:right].any())
                        center += int(newly[c])
                        affected += b-a
                        affected_initial += int((~old[a:b]).sum())
                        affected_new += int(newly[a:b].sum())
                        neighbors += a-left+right-b
                        neighbor_initial += int((~old[left:a]).sum()+(~old[b:right]).sum())
                        neighbor_new += int(newly[left:a].sum()+newly[b:right].sum())
                    rows.append(dict(shape=shape,amplitude_mm=amplitude,duration_s=duration,
                                     sign=sign,points=p,policy=policy,events=events,
                                     detected=detected,center_new=center,affected=affected,
                                     affected_initial=affected_initial,affected_new=affected_new,
                                     neighbors=neighbors,neighbor_initial=neighbor_initial,
                                     neighbor_new=neighbor_new,global_new=int(newly.sum()),
                                     global_initial=int((valid&~old).sum()),
                                     fallbacks=int(fallback),trials=1))
    return rows


def resampled_segments(t,x,valid,target):
    """Never filter across gaps; report actual rational-resampling rate."""
    native = 1/float(np.median(np.diff(t)))
    ratio = Fraction(target/native).limit_denominator(1000)
    actual = native*ratio.numerator/ratio.denominator
    segments = []
    for a,b in contiguous_runs(valid):
        if b-a<20:
            continue
        y = resample_poly(x[a:b],ratio.numerator,ratio.denominator,padtype="line")
        if len(y)<12:
            continue
        center = len(y)//2
        width = max(1,int(round(.05*actual)))
        lo,hi = center-width//2,center-width//2+width
        if lo<2 or hi>len(y)-2:
            continue
        tt = np.arange(len(y))/actual
        step = y.copy()
        step[lo:hi] += 1.
        pulse = y.copy()
        half = max(2,int(round(actual)))
        ids = np.arange(center-half,center+half+1)
        if len(ids) and ids[0]>=2 and ids[-1]<len(y)-2:
            wave = .25*np.cos(np.clip(tt[ids]-tt[center],-1.,1.)*np.pi/2)**2
            pulse[ids] += wave
            ids = ids[wave>1e-12]
        else:
            ids = np.array([],dtype=int)
        segments.append((tt,y,step,pulse,lo,hi,ids))
    return native,actual,segments


def sampling_rows(t,x,valid,config):
    rows = []
    native = 1/float(np.median(np.diff(t)))
    for target in TARGET_RATES_HZ:
        if target>=native*.99:
            continue
        native,actual,segments = resampled_segments(t,x,valid,target)
        if not segments:
            continue
        offsets = np.r_[0,np.cumsum([len(s[1]) for s in segments])]
        events = [(offsets[i]+max(0,s[4]-2),offsets[i]+min(len(s[1]),s[5]+2))
                  for i,s in enumerate(segments)]
        affected = [(offsets[i]+s[4],offsets[i]+s[5]) for i,s in enumerate(segments)]
        pulse_ids = np.concatenate([s[6]+offsets[i] for i,s in enumerate(segments)])
        available = int(offsets[-1])
        for points in (3,5):
            # Concatenate scores, not the raw traces, so no neighborhood bridges gaps.
            base,step,pulse = [np.concatenate([score(s[0],s[j],points) for s in segments])
                               for j in (1,2,3)]
            for p,policy in policies(config,scaled=True):
                if p!=points:
                    continue
                scale = (native/actual)**2
                before,fb = flags(base,p,policy,config,scale)
                step_flag,fs = flags(step,p,policy,config,scale)
                pulse_flag,fp = flags(pulse,p,policy,config,scale)
                new = step_flag&~before
                initial_pulse = ~before[pulse_ids]
                rows.append(dict(target_rate_hz=target,points=p,policy=policy,
                                 available=available,eligible=int(np.isfinite(base).sum()),
                                 rejected=int(before.sum()),retained=available-int(before.sum()),
                                 events=len(events),detected=sum(bool(new[a:b].any()) for a,b in events),
                                 affected=sum(b-a for a,b in affected),
                                 affected_new=sum(int(new[a:b].sum()) for a,b in affected),
                                 pulse_initial=int(initial_pulse.sum()),
                                 pulse_new=int((pulse_flag[pulse_ids]&initial_pulse).sum()),
                                 pulse_samples=len(pulse_ids),pulse_total=int(pulse_flag[pulse_ids].sum()),
                                 fallbacks=int(fb)+int(fs)+int(fp),trials=3))
    return rows


KEYS = {
    "noise_missingness":["perturbation","level","replicate","points","policy"],
    "amplitude_duration":["shape","amplitude_mm","duration_s","sign","points","policy"],
    "sampling_rate":["target_rate_hz","points","policy"],
}
RATIOS = {
    "noise_missingness":{
        "score_eligible_pct":("eligible","available",100),
        "rejection_pct":("rejected","eligible",100),
        "retained_of_original_pct":("retained","original_valid",100),
        "missing_of_original_pct":("missing","original_valid",100),
    },
    "amplitude_duration":{
        "event_detection_pct":("detected","events",100),
        "center_new_pct":("center_new","events",100),
        "affected_new_pct":("affected_new","affected",100),
        "affected_initially_retained_pct":("affected_initial","affected",100),
        "neighbor_loss_pct":("neighbor_new","neighbor_initial",100),
        "global_new_pct":("global_new","global_initial",100),
    },
    "sampling_rate":{
        "score_eligible_pct":("eligible","available",100),
        "retained_pct":("retained","available",100),
        "rejection_pct":("rejected","eligible",100),
        "step_detection_pct":("detected","events",100),
        "step_affected_new_pct":("affected_new","affected",100),
        "pulse_loss_pct":("pulse_new","pulse_initial",100),
        "pulse_total_loss_pct":("pulse_total","pulse_samples",100),
    },
}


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


def inference(frame,kind,rng,repeats):
    keys = KEYS[kind]
    ratios = {**RATIOS[kind],"fallback_pct":("fallbacks","trials",100)}
    people = ratio_people(frame,keys,ratios)
    metrics = list(ratios)
    if kind=="noise_missingness":
        keys = [k for k in keys if k!="replicate"]
        people = people.groupby(["participant",*keys],as_index=False)[metrics].mean()
        strata = ["perturbation"]
    elif kind=="amplitude_duration":
        strata = ["shape","sign"]
    else:
        strata = []
    levels,contrasts = [],[]
    groups = people.groupby(strata[0] if len(strata)==1 else strata) if strata else [((),people)]
    for label,group in groups:
        # Holm across all levels and policies within each morphology/sign or
        # perturbation/metric family, not across unrelated endpoint families.
        family = kind+":"+str(label) if strata else kind
        def reference(row):
            return dict(row,points=3) if row["points"]==5 else None
        a,b = curve_table(group,keys,metrics,family,rng,repeats,reference)
        levels.extend(a)
        contrasts.extend(b)
    return people,levels,contrasts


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
    lines = ["# Three/five-point robustness","",
             f"Held-out participants: {len(by_person)}; recordings: {result['recordings']}.",
             f"Five-point MAD multiplier: {multiplier}.",
             "The same perturbations are applied to all methods; no hyperparameter retuning.",
             "Bootstrap intervals and Holm-adjusted comparisons are five minus three, within policy.",
             "The common mask is frozen; this isolates the curvature stage, not full pipeline robustness.",
             "Sampling artifacts are injected after resampling; natural artifact labels are unavailable.",
             "Impulse duration 0 denotes one sample. Empty experiments have no eligible trials.",
             "", "| Experiment | Participants with trials |","| --- | ---: |"]
    lines.extend(f"| {k} | {v} |" for k,v in sizes.items())
    (out/"robustness_report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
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


if __name__=="__main__":
    main()
