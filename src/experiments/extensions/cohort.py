"""Shared real-recording evaluation with corrected common masks."""
import numpy as np
from src.experiments.ablation.common import load_curvature_recording
from src.experiments.calibration.probes import probe_inputs, probe_sites
from src.pupillometry.config import EYES, PupilConfig
from .metrics import ranked_rows, quantile_rows, control_rows
from .scores import scores_for_pair


def recording_rows(path,seed):
    rec = load_curvature_recording(path)
    t = rec.samples.time_s.to_numpy(float)
    eyes = [rec.samples[f"pupildiameter_{e}"].to_numpy(float) for e in EYES]
    config = PupilConfig()
    rng = np.random.default_rng(seed)
    raw = scores_for_pair(t,eyes,config)
    # Sites are common to both eyes, selected without any adaptive ranker.
    common_invalid = raw[0][0]|raw[1][0]
    common_invalid |= (eyes[1]<config.diameter_min_mm+1)|(eyes[1]>config.diameter_max_mm-1)
    score = np.maximum(raw[0][1]["curvature3"],raw[1][1]["curvature3"])
    sites = probe_sites(t,eyes[0],(common_invalid,score),config)
    # Unilateral signed spikes, with disjoint sites allocated alternately to
    # eyes; shared smooth pulses in both eyes at every site.
    spike_sites = [np.asarray(sites[i::2],dtype=int) for i in range(2)]
    spikes = [probe_inputs(t,x,ids)[0] for x,ids in zip(eyes,spike_sites,strict=True)]
    pulse = [probe_inputs(t,x,sites) for x in eyes]
    perturbed = [scores_for_pair(t,spikes,config),scores_for_pair(t,[p[2] for p in pulse],config)]
    ranks,quantiles,controls = [],[],[]
    for i,eye in enumerate(EYES):
        signals = [eyes[i],spikes[i],pulse[i][2]]
        states = [raw[i],perturbed[0][i],perturbed[1][i]]
        keys = dict(participant=rec.participant,recording=path.stem,task=rec.task,eye=eye)
        ranks.extend(dict(**keys,**row) for row in ranked_rows(
            t,signals,states,spike_sites[i],pulse[i][4],config,rng))
        quantiles.extend(dict(**keys,**row) for row in quantile_rows(
            t,signals,states,spike_sites[i],pulse[i][4],config))
        controls.extend(dict(**keys,**row) for row in control_rows(
            t,signals,states,spike_sites[i],pulse[i][4],config))
    return ranks,quantiles,controls
