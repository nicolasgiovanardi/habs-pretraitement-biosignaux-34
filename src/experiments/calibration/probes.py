"""Shared controlled perturbations and per-recording curvature evaluation."""
import numpy as np
from dataclasses import replace
from numpy.lib.stride_tricks import sliding_window_view
from src.evaluation.metrics import discontinuities, jump_coverage, window_availability
from src.experiments.ablation.common import load_curvature_recording
from src.pupillometry.config import EYES
from src.pupillometry.curvature import (
    adaptive_curvature_threshold, curvature_error, local_linear_loo_score, speed, speed_threshold,
)
from src.pupillometry.masking import artefact_mask


FIXED = "mask_curvature"
QUANTILE = "mask_curvature_quantile"
MAD = "mask_curvature_mad"
FIXED5 = "mask_curvature5"
QUANTILE5 = "mask_curvature5_quantile"
MAD5 = "mask_curvature5_mad"
MULTIPLIERS = (2., 3., 4., 6., 8., 12., 16., 24., 32.)


def probe_sites(t, x, state, config, max_sites=8):
    """Common disjoint proxy-clean sites; never select by an adaptive candidate."""
    invalid, score = state
    dt = float(np.median(np.diff(t)))
    radius = max(3, int(round(1/dt)))
    guard = radius + max(2, int(round(.1/dt)))
    safe = (~invalid & np.isfinite(score) & (score <= config.curvature_cutoff_mm)
            & (x >= config.diameter_min_mm+1.) & (x <= config.diameter_max_mm-1.))
    centers = np.arange(guard+1, len(t)-guard-1, 2*guard+1)
    sites = (centers[sliding_window_view(safe, 2*guard+1)[centers-guard].all(axis=1)].tolist()
             if centers.size else [])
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
    invalid = artefact_mask(t, x, config)
    base = (invalid, curvature_error(t, np.where(invalid, np.nan, x)))
    sites = probe_sites(t, x, base, config)
    spike, step, pulse, spans, pulse_ids = probe_inputs(t, x, sites)
    need5 = any(m in (FIXED5, QUANTILE5, MAD5) for _,m,_ in candidates)
    base5 = (invalid, local_linear_loo_score(t, np.where(invalid, np.nan, x))) if need5 else None
    states, states5 = [], []
    if sites:
        for z in (spike, step, pulse):
            mask = artefact_mask(t, z, config)
            values = np.where(mask, np.nan, z)
            states.append((mask, curvature_error(t, values)))
            if need5:
                states5.append((mask, local_linear_loo_score(t, values)))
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
        mask, scores = local_base
        threshold, status = (cfg.curvature_cutoff_mm, "fixed") if method in (FIXED, FIXED5) else (
            adaptive_curvature_threshold(scores, method, cfg))
        before = mask | (scores > threshold)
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
            perturbed_masks = []
            for mask, scores in local_states:
                cutoff = (cfg.curvature_cutoff_mm if method in (FIXED, FIXED5) else
                          adaptive_curvature_threshold(scores, method, cfg)[0])
                perturbed_masks.append(mask | (scores > cutoff))
            spike_mask, step_mask, pulse_mask = perturbed_masks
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
