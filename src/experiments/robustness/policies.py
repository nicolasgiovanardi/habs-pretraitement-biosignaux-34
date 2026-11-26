"""Frozen threshold policies and shared held-out noise/missingness perturbations."""
import numpy as np
from src.experiments.ablation.common import BLOCK_GAPS_S, MISSING_FRACTIONS, NOISE_FRACTIONS
from src.experiments.calibration.probes import MAD, MAD5, QUANTILE, QUANTILE5
from src.pupillometry.curvature import adaptive_curvature_threshold, curvature_error, local_linear_loo_score
from src.pupillometry.masking import contiguous_runs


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
