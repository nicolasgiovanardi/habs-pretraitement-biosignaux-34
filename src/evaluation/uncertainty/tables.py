"""Inference inputs for historical curvature and adaptive-threshold experiments."""
import numpy as np
import pandas as pd
from pathlib import Path
from src.evaluation.uncertainty.inference import retention_tests
from src.evaluation.uncertainty.curves import curve_table, fixed_reference, ratio_people


def curvature_tables(folder, rng, repeats):
    folder = Path(folder)
    rows,contrasts = [],[]
    def add(people,keys,metrics,family,ref=None):
        a,b = curve_table(people,keys,metrics,family,rng,repeats,ref)
        rows.extend(a)
        contrasts.extend(b)

    q = pd.read_csv(folder/"curvature_threshold_sensitivity.csv")
    ratios = dict(retained_pct=("retained_samples","observed_samples",100),
                  jump_coverage_pct=("covered_jump_episodes","raw_jump_episodes",100),
                  residual_jumps_per_min=("residual_discontinuities","valid_pair_exposure_s",60),
                  curvature_rejected_pct=("curvature_rejected_samples","observed_samples",100))
    keys = ["threshold_mm"]
    add(ratio_people(q,keys,ratios),keys,list(ratios),"threshold",fixed_reference("threshold_mm",.293))

    inj = pd.read_csv(folder/"curvature_amplitude_duration.csv")
    # Impulses are one sample, not a fixed duration in seconds.
    inj.loc[inj["shape"].eq("impulse"),"duration_s"] = 0.
    ratios = dict(detection_pct=("detected_events","eligible_events",100),
                  center_lost_pct=("center_lost","eligible_events",100),
                  affected_rejected_pct=("affected_rejected","affected_samples",100),
                  neighbor_lost_pct=("neighbor_rejected","neighbor_samples",100))
    for (shape,sign), part in inj.groupby(["shape","sign"]):
        keys = ["amplitude_mm","duration_s"]
        add(ratio_people(part,keys,ratios),keys,list(ratios),f"injection:{shape}:sign={sign}")

    q = pd.read_csv(folder/"curvature_neighborhood_ablation.csv")
    q = q[q.feasible.astype(str).str.lower().eq("true")].copy()
    # Match recording-eyes across every stencil at a given retention level.
    # Older CSVs contain rates but not all numerator/denominator pairs.
    metrics = ["retained_pct","jump_coverage_pct","residual_jumps_per_min","score_eligible_pct"]
    unit = ["participant","recording","eye","target_retention_pct"]
    for metric in metrics:
        wide = q.pivot(index=unit,columns="window_points",values=metric).reindex(columns=[3,5,7,9]).dropna()
        people = wide.groupby(["participant","target_retention_pct"]).mean().stack().rename(metric).reset_index()
        if not people.empty:
            add(people,["target_retention_pct","window_points"],[metric],"neighborhood",
                fixed_reference("window_points",3))

    q = pd.read_csv(folder/"curvature_sampling_rate.csv")
    keys = ["target_rate_hz","threshold_strategy"]
    ratios = {}
    for metric,den in (("curvature_rejection_pct","eligible_scores"),
                       ("synthetic_step_detection_pct","synthetic_50ms_step_events"),
                       ("smooth_pulse_rejection_pct","synthetic_smooth_pulse_samples")):
        num = metric+"_numerator"
        q[num] = q[metric]*q[den]/100
        ratios[metric] = (num,den,100)
    # Within-rate strategy pairs are generated from the same segments;
    # different rates may have different eligible recordings/participants.
    add(ratio_people(q,keys,ratios),keys,list(ratios),"sampling_rate",
        fixed_reference("threshold_strategy","fixed"))

    q = pd.read_csv(folder/"curvature_noise_missingness.csv")
    ratios = dict(score_eligible_pct=("score_eligible_samples","available_samples",100),
                  curvature_rejection_pct=("curvature_rejected_samples","score_eligible_samples",100),
                  retained_of_original_valid_pct=("retained_samples","original_valid_samples",100),
                  missing_of_original_valid_pct=("missing_samples","original_valid_samples",100))
    zero = q[q.perturbation.eq("gaussian_noise") & q.level.eq(0)]
    for (kind,unit), part in q.groupby(["perturbation","level_unit"]):
        if kind != "gaussian_noise":
            part = pd.concat([part,zero.assign(perturbation=kind,level_unit=unit)],ignore_index=True)
        keys = ["level","replicate"]
        rep = ratio_people(part,keys,ratios)
        people = rep.groupby(["participant","level"],as_index=False)[list(ratios)].mean()
        add(people,["level"],list(ratios),f"noise_missingness:{kind}:{unit}",fixed_reference("level",0.))

    path = folder/"curvature_threshold_generalization.csv"
    if path.stat().st_size > 1:
        q = pd.read_csv(path)
        if not q.empty:
            keys = ["threshold_strategy"]
            add(q,keys,["retained_pct","jump_coverage_pct","residual_jumps_per_min"],
                "retrospective_threshold_generalization",
                fixed_reference("threshold_strategy","fixed_0.293mm"))
    return rows,contrasts


def adaptive_tables(path,family,rng,repeats,margin,test=True):
    p = pd.read_csv(path)
    metrics = [m for m in ("retention_pct","jump_coverage_pct","usable_windows_pct",
               "spike_detection_pct","step_detection_pct","step_affected_rejection_pct",
               "pulse_rejection_pct","pulse_total_rejection_pct","spike_initial_acceptance_pct",
               "residual_jumps_min") if m in p]
    a,b = curve_table(p,["candidate"],metrics,family,rng,repeats,fixed_reference("candidate","fixed"))
    if not test:
        for row in b:
            row["p_raw"] = row["p_holm"] = np.nan
    return a,b,retention_tests(p,family,margin) if test else []
