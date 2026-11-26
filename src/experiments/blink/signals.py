"""Synthetic blink traces and masking comparators."""
import numpy as np
from dataclasses import replace
from scipy.signal import correlate
from src.pupillometry.masking import artefact_mask, blink_candidates, blink_mask


RATES = (100,200,400)
DURATIONS_MS = (30,50,100,200,350,500,600)
DEPTHS_MM = (.1,.3,.6,1.)
NOISE_MM = (0.,.01,.03)
TEMPLATE_DURATIONS_MS = (50,100,200,350,500)
TEMPLATE_CORRELATION = .9
TEMPLATE_DEPTH_MM = .15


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
