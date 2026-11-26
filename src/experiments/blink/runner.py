"""Synthetic-only blink recovery benchmark with known sample and event truth."""
import argparse
import json
import numpy as np
import pandas as pd
from itertools import product
from pathlib import Path
from scipy.optimize import linear_sum_assignment
from src.evaluation.reporting import write_summary
from src.experiments.blink.signals import (
    DEPTHS_MM, DURATIONS_MS, NOISE_MM, RATES,
    TEMPLATE_CORRELATION, TEMPLATE_DEPTH_MM,
    TEMPLATE_DURATIONS_MS, masks, synthesize,
)
from src.pupillometry.config import BLINK_MASK_VERSION, PupilConfig
from src.pupillometry.masking import contiguous_runs


IOU_MIN = .5


def counts(truth,pred,rate):
    """One-to-one maximum-cardinality matching among interval IoU >= .5."""
    truth,pred = np.asarray(truth,bool),np.asarray(pred,bool)
    true,predicted = list(contiguous_runs(truth)),list(contiguous_runs(pred))
    matched = []
    if true and predicted:
        a, b = np.asarray(true).T[:, :, None]
        c, d = np.asarray(predicted).T[:, None, :]
        overlap = np.maximum(0, np.minimum(b, d)-np.maximum(a, c))
        iou = overlap/(b-a+d-c-overlap)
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
    table = summary[summary.method.eq("current_mask")].pivot(index="scenario", columns="metric", values="estimate")
    write_summary(out/"blink_synthetic_report.md", "Synthetic blink benchmark",
                  "Known simulated disturbances, not natural blink labels. Event matching uses one-to-one IoU >= 0.5. "
                  "Rates are fractions; boundary errors are conditional on matched events. "
                  "All methods see the same traces; no parameters are selected from these results.",
                  table[["event_recall", "sample_f1", "clean_sample_loss"]].reset_index())
    return meta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out_dir",type=Path)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--replicates",type=int,default=12)
    p.add_argument("--repeats",type=int,default=4000)
    print(run(**vars(p.parse_args())))
