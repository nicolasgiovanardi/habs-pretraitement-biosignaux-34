"""Synthetic-only blink recovery benchmark with known sample and event truth."""
import argparse
from dataclasses import replace
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.signal import correlate
from scipy.ndimage import maximum_filter1d

from src.pupillometry.config import PupilConfig, BLINK_MASK_VERSION
from src.pupillometry.masking import artefact_mask, blink_mask, blink_candidates, merge_blink_candidates

RATES = (100,200,400)
DURATIONS_MS = (30,50,100,200,350,500,600)
DEPTHS_MM = (.1,.3,.6,1.)
NOISE_MM = (0.,.01,.03)
IOU_MIN = .5
TEMPLATE_DURATIONS_MS = (50,100,200,350,500)
TEMPLATE_CORRELATION = .9
TEMPLATE_DEPTH_MM = .15


def runs(mask):
    changes = np.diff(np.r_[False,np.asarray(mask,bool),False].astype(np.int8))
    return list(zip(np.flatnonzero(changes==1),np.flatnonzero(changes==-1)))


def synthesize(rate,duration_ms,depth,noise,scenario,rng):
    """Two disjoint artificial events or a negative-control trace.

    Ground truth marks the whole injected disturbance, including its shoulders.
    These are mathematical signal models, not validated eyelid trajectories.
    """
    t = np.arange(4*rate)/rate
    clean = (4.+.12*np.sin(2*np.pi*.35*t+rng.uniform(0,2*np.pi))
             +.05*np.sin(2*np.pi*.8*t+rng.uniform(0,2*np.pi))
             +rng.normal(0,noise,len(t)))
    x = clean.copy()
    truth = np.zeros(len(t),bool)
    if scenario in ("complete","partial"):
        n = max(3,round(duration_ms*rate/1000))
        phase = (np.arange(n)+.5)/n
        for center in (1.,2.8):
            a = round(center*rate)-n//2
            b = a+n
            truth[a:b] = True
            x[a:b] -= depth*np.sin(np.pi*phase)**2
            if scenario=="complete":
                middle = (phase>=.25)&(phase<.75)
                x[a:b][middle] = np.nan
    elif scenario=="smooth_control":
        # Smooth physiological-like constriction is deliberately a negative.
        x -= .35*np.exp(-.5*((t-2.)/.35)**2)
    elif scenario=="spike_control":
        x[rate] += .7
        x[2*rate] -= .7
    elif scenario!="clean_control":
        raise ValueError("Unknown synthetic scenario")
    return t,x,truth


def template_mask(t,x,invalid):
    """Training-free, finite-window cosine-dip comparator; fixed thresholds.

    Greedy nonmaximum suppression across durations. The comparator cannot
    fit windows containing missing values; the independent invalid mask is
    unioned by the caller. It is not a validated blink classifier.
    """
    dt = float(np.median(np.diff(t)))
    finite = ~invalid
    y = np.where(finite,x,0.)
    candidates = []
    for ms in TEMPLATE_DURATIONS_MS:
        n = max(3,round(ms/1000/dt))
        if n>len(y):
            continue
        b = -np.sin(np.pi*(np.arange(n)+.5)/n)**2
        b -= b.mean()
        norm2 = np.dot(b,b)
        kernel = np.ones(n)
        count = correlate(finite.astype(float),kernel,mode="valid")
        total = correlate(y,kernel,mode="valid")
        ss = np.maximum(0,correlate(y*y,kernel,mode="valid")-total*total/n)
        dot = correlate(y,b,mode="valid")
        corr = np.divide(dot,np.sqrt(ss*norm2),out=np.zeros_like(dot),where=ss>1e-12)
        amplitude = dot/norm2
        for a in np.flatnonzero((count>=n-.5)&(corr>=TEMPLATE_CORRELATION)&
                                (amplitude>=TEMPLATE_DEPTH_MM)):
            candidates.append((float(corr[a]),int(a),int(a+n)))
    result = np.zeros(len(x),bool)
    for _,a,b in sorted(candidates,reverse=True):
        if not result[a:b].any():
            result[a:b] = True
    return result


def masks(t,x,config):
    invalid = ~np.isfinite(x)|(x<config.diameter_min_mm)|(x>config.diameter_max_mm)
    pupil = np.where(invalid,np.nan,x)
    us = np.rint((t-t[0])*1e6).astype(np.int64)
    no_merge = replace(config,blink_merge_gap_s=0.)
    no_pad = replace(config,mask_margin_s=0.)
    result = {
        "missing_range":invalid,
        "candidate_no_duration":invalid|blink_candidates(pupil,config.blink_delta_mm),
        "duration_no_merge":invalid|blink_mask(pupil,us,no_merge),
        "duration_merge_no_padding":artefact_mask(t,x,no_pad),
        "blink_events_only":blink_mask(pupil,us,config),
        "current_mask":artefact_mask(t,x,config),
        "template_plus_invalid":invalid|template_mask(t,x,invalid),
    }
    for gap in (.02,):
        result[f"gap_{gap*1000:g}ms"] = artefact_mask(t,x,replace(config,blink_merge_gap_s=gap))
    result["gap_0ms"] = artefact_mask(t,x,no_merge)
    result["padding_40ms"] = artefact_mask(t,x,replace(config,mask_margin_s=.04))
    diffs = np.abs(np.diff(pupil))
    diffs = diffs[np.isfinite(diffs)&(diffs>0)]
    for multiplier,q in ((3.,.95),(8.,.95),(5.,.90),(5.,.99)):
        delta = max(float(multiplier*np.quantile(diffs,q)),np.finfo(float).tiny) if len(diffs) else None
        result[f"delta_{multiplier:g}_q{q:g}"] = artefact_mask(t,x,replace(config,blink_delta_mm=delta))
    return result


def counts(truth,pred,rate):
    """One-to-one maximum-cardinality matching among interval IoU >= .5."""
    truth,pred = np.asarray(truth,bool),np.asarray(pred,bool)
    true,predicted = runs(truth),runs(pred)
    matched = []
    if true and predicted:
        iou = np.zeros((len(true),len(predicted)))
        for i,(a,b) in enumerate(true):
            for j,(c,d) in enumerate(predicted):
                overlap = max(0,min(b,d)-max(a,c))
                iou[i,j] = overlap/(b-a+d-c-overlap)
        eligible = iou>=IOU_MIN
        # Cardinality dominates IoU tie-breaking.
        weight = eligible*(1+iou/(1+min(iou.shape)))
        ii,jj = linear_sum_assignment(weight,maximize=True)
        matched = [(i,j) for i,j in zip(ii,jj) if eligible[i,j]]
    tp = int((truth&pred).sum())
    fp = int((~truth&pred).sum())
    fn = int((truth&~pred).sum())
    tn = int((~truth&~pred).sum())
    return dict(tp=tp,fp=fp,fn=fn,tn=tn,true_events=len(true),
                predicted_events=len(predicted),matched_events=len(matched),
                overlap_events=sum(bool(pred[a:b].any()) for a,b in true),
                event_iou_sum=sum(iou[i,j] for i,j in matched),
                onset_abs_ms=sum(abs(predicted[j][0]-true[i][0])*1000/rate for i,j in matched),
                offset_abs_ms=sum(abs(predicted[j][1]-true[i][1])*1000/rate for i,j in matched),
                duration_abs_ms=sum(abs((predicted[j][1]-predicted[j][0])-
                                        (true[i][1]-true[i][0]))*1000/rate for i,j in matched),
                negative_trace_minutes=len(truth)/rate/60 if not true else 0.,
                negative_trace_false_events=len(predicted) if not true else 0)


METRICS = {
    "sample_precision":lambda d:(d.tp,d.tp+d.fp),
    "sample_recall":lambda d:(d.tp,d.tp+d.fn),
    "sample_specificity":lambda d:(d.tn,d.tn+d.fp),
    "sample_f1":lambda d:(2*d.tp,2*d.tp+d.fp+d.fn),
    "sample_iou":lambda d:(d.tp,d.tp+d.fp+d.fn),
    "clean_sample_loss":lambda d:(d.fp,d.fp+d.tn),
    "event_precision":lambda d:(d.matched_events,d.predicted_events),
    "event_recall":lambda d:(d.matched_events,d.true_events),
    "event_f1":lambda d:(2*d.matched_events,d.true_events+d.predicted_events),
    "any_overlap_event_recall":lambda d:(d.overlap_events,d.true_events),
    "matched_event_iou":lambda d:(d.event_iou_sum,d.matched_events),
    "onset_mae_ms":lambda d:(d.onset_abs_ms,d.matched_events),
    "offset_mae_ms":lambda d:(d.offset_abs_ms,d.matched_events),
    "duration_mae_ms":lambda d:(d.duration_abs_ms,d.matched_events),
    "false_events_per_negative_min":lambda d:(d.negative_trace_false_events,d.negative_trace_minutes),
}
GROUPS = ["scenario","rate_hz","duration_ms","depth_mm","noise_mm","method"]


def summarize(frame,keys,weights):
    """Pool counts within each seed, then bootstrap independent seed clusters.

    Estimates are equal-seed mean ratios; missing denominators are undefined.
    The same bootstrap weights preserve paired seed draws across conditions.
    """
    numeric = list(counts(np.zeros(1,bool),np.zeros(1,bool),100))
    pooled = frame.groupby(["seed",*keys],as_index=False)[numeric].sum()
    records = []
    for group,d in pooled.groupby(keys,sort=True):
        d = d.sort_values("seed")
        w = weights[:,d.seed.to_numpy(int)]
        for metric,fn in METRICS.items():
            num,den = (np.asarray(v,float) for v in fn(d))
            valid = den>0
            values = np.divide(num,den,out=np.zeros_like(num),where=valid)
            n = int(valid.sum())
            estimate = float(values[valid].mean()) if n else np.nan
            if n>=2:
                denom = w@valid.astype(float)
                draws = np.divide(w@values,denom,out=np.full(len(w),np.nan),where=denom>0)
                lo,hi = np.nanquantile(draws,[.025,.975])
            else:
                lo=hi=np.nan
            records.append(dict(zip(keys,group),metric=metric,estimate=estimate,
                                ci_low=lo,ci_high=hi,defined_seeds=n))
    return pd.DataFrame(records)


def run(out_dir,*,seed=42,replicates=12,repeats=4000):
    if replicates<2 or repeats<1000:
        raise ValueError("Need >=2 independent seeds and >=1000 bootstrap replicates")
    out = Path(out_dir)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError("Use a new or empty synthetic blink output folder")
    out.mkdir(parents=True,exist_ok=True)
    config = PupilConfig()
    records = []
    for rep,sequence in enumerate(np.random.SeedSequence(seed).spawn(replicates)):
        rng = np.random.default_rng(sequence)
        for rate,noise in product(RATES,NOISE_MM):
            conditions = [("complete",d,1.5) for d in DURATIONS_MS]
            conditions += [("partial",d,a) for d,a in product(DURATIONS_MS,DEPTHS_MM)]
            conditions += [(s,0,0.) for s in ("clean_control","smooth_control","spike_control")]
            for scenario,duration,depth in conditions:
                t,x,truth = synthesize(rate,duration,depth,noise,scenario,rng)
                for method,pred in masks(t,x,config).items():
                    records.append(dict(seed=rep,scenario=scenario,rate_hz=rate,
                                        duration_ms=duration,depth_mm=depth,noise_mm=noise,
                                        method=method,**counts(truth,pred,rate)))
    frame = pd.DataFrame(records)
    frame.to_csv(out/"blink_synthetic_trials.csv",index=False)
    weights = np.random.default_rng(seed+1).multinomial(replicates,np.full(replicates,1/replicates),
                                                       size=repeats).astype(float)
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        detail = summarize(frame,GROUPS,weights)
        summary = summarize(frame,["scenario","method"],weights)
    detail.to_csv(out/"blink_synthetic_conditions.csv",index=False)
    summary.to_csv(out/"blink_synthetic_summary.csv",index=False)
    meta = dict(seed=seed,independent_synthetic_replicates=replicates,bootstrap_repeats=repeats,
                blink_mask_version=BLINK_MASK_VERSION,methods=sorted(frame.method.unique().tolist()),
                rates_hz=list(RATES),durations_ms=list(DURATIONS_MS),partial_depths_mm=list(DEPTHS_MM),
                noise_mm=list(NOISE_MM),event_iou_threshold=IOU_MIN,
                trials=int(len(frame)),synthetic_only=True,
                template=dict(durations_ms=list(TEMPLATE_DURATIONS_MS),correlation=TEMPLATE_CORRELATION,
                              minimum_depth_mm=TEMPLATE_DEPTH_MM))
    (out/"blink_synthetic_metadata.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
    lines = ["# Synthetic blink benchmark","",
             "Known simulated disturbance intervals; not natural blink labels.",
             "Event matching requires one-to-one IoU >= 0.5. Rates are fractions, not percentages.",
             "Boundary error is conditional on a matched event. Undefined metrics remain missing.",
             "All methods see the same generated traces; no parameters are selected from these results.",
             "", "| Scenario | Current mask event recall | Sample F1 | Clean sample loss |",
             "| --- | ---: | ---: | ---: |"]
    for scenario in sorted(frame.scenario.unique()):
        s = summary[(summary.scenario==scenario)&(summary.method=="current_mask")].set_index("metric")
        lines.append("| "+scenario+" | "+" | ".join(
            f"{s.loc[m,'estimate']:.4f}" for m in ("event_recall","sample_f1","clean_sample_loss"))+" |")
    (out/"blink_synthetic_report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    return meta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out_dir",type=Path)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--replicates",type=int,default=12)
    p.add_argument("--repeats",type=int,default=4000)
    print(run(**vars(p.parse_args())))


if __name__=="__main__":
    main()
