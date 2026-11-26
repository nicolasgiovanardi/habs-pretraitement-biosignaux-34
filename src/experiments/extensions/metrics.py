"""Comparable count endpoints for masks, injections and smooth pulses."""
from dataclasses import replace
import numpy as np
from src.evaluation.metrics import discontinuities, jump_coverage, window_availability
from src.pupillometry.curvature import adaptive_curvature_threshold, speed, speed_threshold
from .scores import CLEAR, METHODS, STENCILS, matched_mask, rank_indices

TARGETS = (97,98,99)
QUANTILES = (.90,.95,.97,.977,.99,.995)


def mask_metrics(t,x,removed,limit):
    observed = np.isfinite(x)
    output = np.where(removed,np.nan,x)
    jumps, covered, _ = jump_coverage(t,x,limit,removed)
    d = discontinuities(t,output,limit)
    w = window_availability(t,np.isfinite(output))
    return dict(observed=int(observed.sum()), retained=int(np.isfinite(output).sum()),
                jumps=jumps, covered=covered, residual=d["residual_discontinuities"],
                exposure=d["evaluated_pair_duration_s"], windows=w["total_2s_windows"],
                usable=w["usable_2s_windows"])


def probe_metrics(before, spike, pulse, sites, pulse_ids, joint_before):
    all_sites, all_pulse_ids = sites, pulse_ids
    centers = sites[~joint_before[sites]]
    neighbors = np.array(sorted({int(c)+j for c in sites for j in (-2,-1,1,2)}
                                -set(sites)),dtype=int)
    neighbors = neighbors[~joint_before[neighbors]]
    pulse_ids = pulse_ids[~joint_before[pulse_ids]]
    return dict(spike_all=len(all_sites) if spike is not None else 0,
                spike_rejected=int(spike[all_sites].sum()) if spike is not None else 0,
                pulse_all=len(all_pulse_ids) if pulse is not None else 0,
                pulse_rejected=int(pulse[all_pulse_ids].sum()) if pulse is not None else 0,
                spike_total=len(centers) if spike is not None else 0,
                spike_new=int((spike&~before)[centers].sum()) if spike is not None else 0,
                neighbor_total=len(neighbors) if spike is not None else 0,
                neighbor_new=int((spike&~before)[neighbors].sum()) if spike is not None else 0,
                pulse_total=len(pulse_ids) if pulse is not None else 0,
                pulse_new=int((pulse&~before)[pulse_ids].sum()) if pulse is not None else 0)


def ranked_rows(t,signals,states,sites,pulse_ids,config,rng):
    """Pairwise common support plus a four-stencil common-support panel.

    Recompute masks/scores on each perturbed trace. Exact retained counts are
    matched within scenario; perturbation metrics condition on common original
    acceptance. Unattainable budgets are explicitly recorded, never filled.
    """
    observed = [np.isfinite(x) for x in signals]
    limit = speed_threshold(speed(t,signals[0]),config.speed_mad_multiplier)
    tie_order = rng.permutation(len(t))
    panels = [("pairwise",other,(CLEAR,other)) for other in METHODS if other!=CLEAR]
    panels.extend([("all_baselines","all",METHODS),("stencil","all",STENCILS)])
    rows = []
    for panel,comparison,methods in panels:
        ranks = []
        for base,scores in states:
            common = np.logical_and.reduce([np.isfinite(scores[m]) for m in methods])
            ranks.append((base,common,{m:rank_indices(scores[m],common,tie_order) for m in methods}))
        for target in TARGETS:
            masks = [{m:matched_mask(base,obs,ranks[m],target) for m in methods}
                     for obs,(base,common,ranks) in zip(observed,ranks,strict=True)]
            feasible = [all(v is not None for v in group.values()) for group in masks]
            joint_before = (np.logical_or.reduce(list(masks[0].values())) if feasible[0] else None)
            for m in methods:
                row = dict(panel=panel,comparison=comparison,method=m,target=target,
                           feasible=feasible[0], spike_feasible=feasible[1], pulse_feasible=feasible[2],
                           common_eligible=int(ranks[0][1].sum()), observed_total=int(observed[0].sum()),
                           score_eligible=int(np.isfinite(states[0][1][m]).sum()))
                if feasible[0]:
                    before = masks[0][m]
                    score = states[0][1][m]
                    row.update(zero_rankable=int((ranks[0][1] & (score==0)).sum()),
                               zero_selected=int((before & ranks[0][1] & (score==0)).sum()))
                    row.update(mask_metrics(t,signals[0],before,limit))
                    row.update(probe_metrics(before,masks[1][m] if feasible[1] else None,
                                             masks[2][m] if feasible[2] else None,
                                             sites,pulse_ids,joint_before))
                rows.append(row)
    return rows


def quantile_rows(t,signals,states,sites,pulse_ids,config):
    limit = speed_threshold(speed(t,signals[0]),config.speed_mad_multiplier)
    rows = []
    for method in ("curvature3",CLEAR):
        for q in QUANTILES:
            cfg = replace(config,curvature_quantile=q)
            masks, statuses, thresholds = [],[],[]
            for base,scores in states:
                score = scores[method]
                tau,status = adaptive_curvature_threshold(score,"mask_curvature5_quantile",cfg)
                masks.append(base | (score>tau))
                statuses.append(status)
                thresholds.append(tau)
            rows.append(dict(method=method,quantile=q,threshold_mm=thresholds[0],
                             adaptive=statuses[0]=="adaptive", spike_adaptive=statuses[1]=="adaptive",
                             pulse_adaptive=statuses[2]=="adaptive",
                             score_eligible=int(np.isfinite(states[0][1][method]).sum()),
                             **mask_metrics(t,signals[0],masks[0],limit),
                             **probe_metrics(*masks,sites,pulse_ids,masks[0])))
    return rows

def control_rows(t,signals,states,sites,pulse_ids,config):
    limit = speed_threshold(speed(t,signals[0]),config.speed_mad_multiplier)
    raw = [~np.isfinite(x) for x in signals]
    rows = []
    for method,masks in (("raw",raw),("mask_only",[state[0] for state in states])):
        rows.append(dict(method=method,**mask_metrics(t,signals[0],masks[0],limit),
                         **probe_metrics(*masks,sites,pulse_ids,masks[0])))
    return rows
