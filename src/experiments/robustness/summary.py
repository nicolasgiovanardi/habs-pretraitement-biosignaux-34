"""Participant-level robustness endpoints and paired inference."""
from src.evaluation.uncertainty.curves import curve_table, ratio_people


KEYS = {
    "noise_missingness":["perturbation","level","replicate","points","policy"],
    "amplitude_duration":["shape","amplitude_mm","duration_s","sign","points","policy"],
    "sampling_rate":["target_rate_hz","points","policy"],
}
RATIOS = {
    "noise_missingness":{
        "score_eligible_pct":("eligible","available",100),
        "rejection_pct":("rejected","eligible",100),
        "retained_of_original_pct":("retained","original_valid",100),
        "missing_of_original_pct":("missing","original_valid",100),
    },
    "amplitude_duration":{
        "event_detection_pct":("detected","events",100),
        "center_new_pct":("center_new","events",100),
        "affected_new_pct":("affected_new","affected",100),
        "affected_initially_retained_pct":("affected_initial","affected",100),
        "neighbor_loss_pct":("neighbor_new","neighbor_initial",100),
        "global_new_pct":("global_new","global_initial",100),
    },
    "sampling_rate":{
        "score_eligible_pct":("eligible","available",100),
        "retained_pct":("retained","available",100),
        "rejection_pct":("rejected","eligible",100),
        "step_detection_pct":("detected","events",100),
        "step_affected_new_pct":("affected_new","affected",100),
        "pulse_loss_pct":("pulse_new","pulse_initial",100),
        "pulse_total_loss_pct":("pulse_total","pulse_samples",100),
    },
}


def inference(frame,kind,rng,repeats):
    keys = KEYS[kind]
    ratios = {**RATIOS[kind],"fallback_pct":("fallbacks","trials",100)}
    people = ratio_people(frame,keys,ratios)
    metrics = list(ratios)
    if kind=="noise_missingness":
        keys = [k for k in keys if k!="replicate"]
        people = people.groupby(["participant",*keys],as_index=False)[metrics].mean()
        strata = ["perturbation"]
    elif kind=="amplitude_duration":
        strata = ["shape","sign"]
    else:
        strata = []
    levels,contrasts = [],[]
    groups = people.groupby(strata[0] if len(strata)==1 else strata) if strata else [((),people)]
    for label,group in groups:
        # Holm across all levels and policies within each morphology/sign or
        # perturbation/metric family, not across unrelated endpoint families.
        family = kind+":"+str(label) if strata else kind
        def reference(row):
            return dict(row,points=3) if row["points"]==5 else None
        a,b = curve_table(group,keys,metrics,family,rng,repeats,reference)
        levels.extend(a)
        contrasts.extend(b)
    return people,levels,contrasts
