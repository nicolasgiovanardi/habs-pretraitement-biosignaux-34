"""Participant-pooled outcomes and paired bootstrap contrasts."""
import numpy as np
import pandas as pd
from src.evaluation.uncertainty.curves import curve_table, ratio_people

RATIOS = {
    "retention_pct": ("retained","observed",100),
    "coverage_pct": ("covered","jumps",100),
    "residual_jumps_min": ("residual","exposure",60),
    "usable_windows_pct": ("usable","windows",100),
    "spike_detection_pct": ("spike_new","spike_total",100),
    "neighbor_loss_pct": ("neighbor_new","neighbor_total",100),
    "pulse_loss_pct": ("pulse_new","pulse_total",100),
    "spike_absolute_pct": ("spike_rejected","spike_all",100),
    "pulse_absolute_pct": ("pulse_rejected","pulse_all",100),
}


def write_cohort(frame,out,kind,seed,repeats):
    keys = (["panel","comparison","method","target"] if kind=="matched"
            else ["method","quantile"] if kind=="quantile" else ["method"])
    frame.to_csv(out/f"{kind}_recording_eyes.csv",index=False)
    if kind=="matched":
        feasibility = frame.groupby(keys,as_index=False).agg(
            recording_eyes=("feasible","size"),feasible=("feasible","sum"),
            spike_feasible=("spike_feasible","sum"),pulse_feasible=("pulse_feasible","sum"),
            common_eligible=("common_eligible","sum"),observed=("observed_total","sum"))
        feasibility.to_csv(out/"matched_feasibility.csv",index=False)
        frame = frame.loc[frame.feasible].copy()
    elif kind=="quantile":
        frame.groupby(keys,as_index=False).agg(
            recording_eyes=("adaptive","size"),adaptive=("adaptive","sum"),
            spike_adaptive=("spike_adaptive","sum"),pulse_adaptive=("pulse_adaptive","sum"),
            median_threshold_mm=("threshold_mm","median")).to_csv(out/"quantile_thresholds.csv",index=False)
    if frame.empty:
        raise ValueError(f"No feasible {kind} recording-eyes")
    people = ratio_people(frame,keys,RATIOS)
    people.to_csv(out/f"{kind}_participants.csv",index=False)
    groups = people.groupby(keys)[list(RATIOS)]
    groups.mean().join(groups.count().add_suffix("_n")).reset_index().to_csv(
        out/f"{kind}_summary.csv",index=False)
    rng = np.random.default_rng(seed)
    levels, contrasts = curve_table(
        people,keys,list(RATIOS),kind,rng,repeats,
        (lambda r: dict(r,method="curvature5")) if kind=="matched" else
        (lambda r: dict(r,quantile=.977)) if kind=="quantile" else None)
    pd.DataFrame(levels).to_csv(out/f"{kind}_intervals.csv",index=False)
    if contrasts:
        pd.DataFrame(contrasts).to_csv(out/f"{kind}_contrasts.csv",index=False)
