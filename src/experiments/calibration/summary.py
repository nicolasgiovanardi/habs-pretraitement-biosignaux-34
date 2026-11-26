"""Participant-pooled calibration metrics, selection and paired inference."""
import numpy as np
from scipy.stats import bootstrap
from src.evaluation.uncertainty.inference import retention_tests
from src.evaluation.uncertainty.curves import curve_table
from src.experiments.calibration.probes import FIXED, FIXED5, MAD, MAD5, MULTIPLIERS, QUANTILE, QUANTILE5
from src.pupillometry.config import MAD_MULTIPLIER
from threadpoolctl import threadpool_limits


COUNT_PAIRS = {
    "retention_pct": ("retained_samples", "observed_samples"),
    "jump_coverage_pct": ("covered_jumps", "raw_jumps"),
    "usable_windows_pct": ("usable_windows", "total_windows"),
    "spike_detection_pct": ("spike_new_centers", "spike_events"),
    "step_detection_pct": ("step_new_events", "step_events"),
    "step_affected_rejection_pct": ("step_new_samples", "step_samples"),
    "pulse_rejection_pct": ("pulse_new_rejections", "pulse_initially_retained"),
    "pulse_total_rejection_pct": ("pulse_total_rejections", "pulse_samples"),
    "spike_initial_acceptance_pct": ("spike_initially_retained", "spike_events"),
}


def participant_metrics(frame):
    counts = sorted({c for pair in COUNT_PAIRS.values() for c in pair}
                    | {"residual_count", "residual_exposure_s"})
    result = frame.groupby(["participant", "candidate"], as_index=False)[counts].sum(min_count=1)
    for metric, (num, denom) in COUNT_PAIRS.items():
        result[metric] = 100*result[num]/result[denom].replace(0, np.nan)
    result["residual_jumps_min"] = 60*result.residual_count/result.residual_exposure_s.replace(0, np.nan)
    return result


def summarize(frame):
    people = participant_metrics(frame)
    metrics = [*COUNT_PAIRS, "residual_jumps_min"]
    groups = people.groupby("candidate")[metrics]
    summary = groups.mean().join(groups.count().add_suffix("_n"))
    summary["participants"] = people.groupby("candidate").participant.nunique()
    summary["median_threshold_mm"] = frame.groupby("candidate").threshold_mm.median()
    summary["fallback_recording_eyes"] = frame.assign(
        fallback=~frame.threshold_status.isin(["fixed", "adaptive"])).groupby("candidate").fallback.sum()
    return summary.reset_index(), people


def choose_multiplier(summary, min_retention=97., max_pulse_rejection=.1, prefix="mad_"):
    """Maximize incremental spike detection subject to declared constraints."""
    mad = summary[summary.candidate.str.startswith(prefix)].copy()
    mad["multiplier"] = mad.candidate.str.removeprefix(prefix).astype(float)
    mad["feasible"] = ((mad.retention_pct >= min_retention)
                       & (mad.pulse_rejection_pct <= max_pulse_rejection)
                       & mad.spike_detection_pct.notna()
                       & mad.pulse_rejection_pct.notna())
    feasible = mad[mad.feasible].sort_values(
        ["spike_detection_pct", "jump_coverage_pct", "multiplier"],
        ascending=[False, False, False])
    return (float(feasible.multiplier.iloc[0]) if len(feasible) else None), mad


def paired_differences(people, seed=42, repeats=4000):
    metrics = ("retention_pct", "jump_coverage_pct", "usable_windows_pct",
               "pulse_rejection_pct", "spike_detection_pct", "residual_jumps_min")
    rng = np.random.default_rng(seed)
    rows = []
    for metric in metrics:
        wide = people.pivot(index="participant", columns="candidate", values=metric)
        for candidate in wide.columns:
            if candidate == "fixed":
                continue
            delta = (wide[candidate]-wide["fixed"]).dropna().to_numpy()
            n = len(delta)
            ci = (bootstrap((delta,), np.mean, n_resamples=repeats, method="percentile",
                            random_state=rng).confidence_interval if n > 1 else (np.nan, np.nan))
            rows.append(dict(candidate=candidate, metric=metric, paired_participants=n,
                             mean_difference=float(delta.mean()) if n else np.nan,
                             ci_low=ci[0], ci_high=ci[1]))
    return rows


COMMON = (("fixed", FIXED, None), ("quantile", QUANTILE, None),
          ("mad3", MAD, MAD_MULTIPLIER),
          ("fixed5", FIXED5, None), ("quantile5", QUANTILE5, None))
REFERENCES = {"fixed5":"fixed", "quantile5":"quantile", "mad5":"mad3"}


def calibration_candidates():
    return [*COMMON, *((f"mad5_{m:g}",MAD5,m) for m in MULTIPLIERS)]


def summarize_joint(frame):
    summary, people = summarize(frame)
    keys = ["participant", "candidate"]
    ratios = {
        "spike_neighbor_loss_pct": ("spike_neighbors_new_rejections", "spike_neighbors_initially_retained"),
        "score_eligible_pct": ("score_eligible", "observed_samples"),
    }
    sums = frame.groupby(keys)[sorted({c for pair in ratios.values() for c in pair})].sum()
    for name, (num, den) in ratios.items():
        sums[name] = 100*sums[num]/sums[den].replace(0, np.nan)
    people = people.merge(sums[list(ratios)].reset_index(), on=keys, validate="one_to_one")
    groups = people.groupby("candidate")[list(ratios)]
    extra = groups.mean().join(groups.count().add_suffix("_n"))
    return summary.merge(extra.reset_index(), on="candidate", validate="one_to_one"), people


def joint_inference(people, seed=42, repeats=4000, margin=.5):
    """Pair equal threshold policies; separate from historical fixed-reference contrasts."""
    metrics = ["retention_pct","jump_coverage_pct","usable_windows_pct",
               "spike_detection_pct","step_detection_pct","step_affected_rejection_pct",
               "pulse_rejection_pct","pulse_total_rejection_pct","spike_initial_acceptance_pct",
               "residual_jumps_min","spike_neighbor_loss_pct","score_eligible_pct"]
    def reference(row):
        name = REFERENCES.get(row["candidate"])
        return {"candidate":name} if name is not None else None
    with threadpool_limits(limits=1):
        levels, contrasts = curve_table(people,["candidate"],metrics,"five_vs_three",
                                       np.random.default_rng(seed),repeats,reference)
    tests = retention_tests(people, "five_vs_three", margin, references=REFERENCES)
    return levels,contrasts,tests
