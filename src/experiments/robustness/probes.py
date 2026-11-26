"""Held-out morphology and sampling-rate probes for three/five-point curvature."""
import numpy as np
from fractions import Fraction
from src.experiments.ablation.common import (
    AMPLITUDES_MM, DURATIONS_S, TARGET_RATES_HZ, _select_sites, artifact_wave, event_counts,
    resample_valid_runs,
)
from src.experiments.robustness.policies import flags, policies, score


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
                altered[a:b] += sign*amplitude*artifact_wave(shape, b-a)
            for points in (3,5):
                s = updated_score(t,altered,baseline[points],spans,points)
                for p,policy in methods:
                    if p!=points:
                        continue
                    rejected,fallback = flags(s,points,policy,config)
                    old = before[p,policy]
                    newly = rejected&~old
                    rows.append(dict(shape=shape, amplitude_mm=amplitude, duration_s=duration,
                                     sign=sign, points=p, policy=policy,
                                     **event_counts(spans, newly, old, flank),
                                     global_new=int(newly.sum()), global_initial=int((valid&~old).sum()),
                                     fallbacks=int(fallback), trials=1))
    return rows


def resampled_segments(t,x,valid,target):
    """Never filter across gaps; report actual rational-resampling rate."""
    native = 1/float(np.median(np.diff(t)))
    ratio = Fraction(target/native).limit_denominator(1000)
    actual = native*ratio.numerator/ratio.denominator
    segments = []
    for _, y in resample_valid_runs(x, valid, ratio):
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
