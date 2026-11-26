"""Participant-paired runtime summaries, speedups and scaling statistics."""
import numpy as np
import pandas as pd
from scipy.stats import bootstrap as bootstrap_ci
from src.experiments.efficiency.measurement import CURVATURE
from src.pupillometry.config import BATCH_PIPELINES, CURVATURE_PIPELINES


def median_trials(trials, keys):
    return trials.groupby([*keys, "method"], as_index=False).agg(
        wall_ns=("wall_ns", "median"), cpu_ns=("cpu_ns", "median"),
        eye_samples=("eye_samples", "first"),
        observed_samples=("observed_samples", "first"),
        retained_samples=("retained_samples", "first"),
        peak_traced_bytes=("peak_traced_bytes", "first"))


def speedup_intervals(log_ratios, seed, repeats):
    """Paired percentile bootstrap: resample participant rows jointly."""
    x = np.asarray(log_ratios, float)
    if len(x) < 2:
        return np.full((2, x.shape[1]), np.nan)
    ci = bootstrap_ci((x,), np.mean, axis=0, method="percentile",
                      n_resamples=repeats, batch=128, rng=np.random.default_rng(seed)).confidence_interval
    return np.exp([ci.low, ci.high])


def summarize_real(trials, seed=42, bootstrap=4000, methods=BATCH_PIPELINES):
    """Pair methods on the exact same recordings, then aggregate within participant."""
    per_recording = median_trials(trials, ["participant", "recording"])
    expected = set(methods)
    for _, group in per_recording.groupby(["participant", "recording"]):
        if set(group.method) != expected or group.eye_samples.nunique() != 1:
            raise ValueError("Incomplete or unequal paired benchmark")
    if (per_recording.wall_ns <= 0).any():
        raise ValueError("Nonpositive timing")
    totals = per_recording.groupby(["participant", "method"], as_index=False).agg(
        wall_ns=("wall_ns", "sum"), cpu_ns=("cpu_ns", "sum"),
        eye_samples=("eye_samples", "sum"),
        observed_samples=("observed_samples", "sum"),
        retained_samples=("retained_samples", "sum"))
    totals["retained_pct"] = 100*totals.retained_samples/totals.observed_samples.replace(0, np.nan)
    totals["throughput_eye_samples_s"] = 1e9*totals.eye_samples/totals.wall_ns
    times = totals.pivot(index="participant", columns="method", values="wall_ns")
    ratios = times.div(times[CURVATURE], axis=0)
    if ratios.isna().any().any():
        raise ValueError("Incomplete participant pairs")
    n = len(times)
    logs = np.log(ratios[list(methods)].to_numpy())
    intervals = speedup_intervals(logs, seed, bootstrap)
    result = []
    for i, method in enumerate(methods):
        r = per_recording[per_recording.method.eq(method)]
        p = totals[totals.method.eq(method)]
        log_ratio, ci = logs[:, i], intervals[:, i]
        result.append(dict(
            method=method, participants=n, recordings=len(r),
            median_recording_wall_ms=r.wall_ns.median()/1e6,
            p95_recording_wall_ms=r.wall_ns.quantile(.95)/1e6,
            median_recording_cpu_ms=r.cpu_ns.median()/1e6,
            total_wall_s=r.wall_ns.sum()/1e9,
            total_eye_samples=int(r.eye_samples.sum()),
            pooled_eye_samples_s=1e9*r.eye_samples.sum()/r.wall_ns.sum(),
            median_participant_eye_samples_s=p.throughput_eye_samples_s.median(),
            median_peak_traced_mib=r.peak_traced_bytes.median()/2**20,
            max_peak_traced_mib=r.peak_traced_bytes.max()/2**20,
            participant_mean_retained_pct=p.retained_pct.mean(),
            curvature_speedup_geomean=np.exp(log_ratio.mean()),
            curvature_speedup_ci_low=ci[0], curvature_speedup_ci_high=ci[1],
            curvature_faster_participants=int((log_ratio > 0).sum())))
    speedup = ratios.rename_axis(columns="method").stack().rename("curvature_speedup").reset_index()
    return pd.DataFrame(result), per_recording, speedup


def curvature_pairwise(per_recording, seed=42, bootstrap=4000):
    """All three curvature variants as references on the same participant panel."""
    totals = per_recording.groupby(["participant", "method"]).wall_ns.sum().unstack()
    if totals.isna().any().any() or (totals <= 0).any().any():
        raise ValueError("Incomplete or nonpositive paired timings")
    n = len(totals)
    pairs = [(ref, method) for ref in CURVATURE_PIPELINES if ref in totals
             for method in totals if method != ref]
    if not pairs:
        return pd.DataFrame()
    logs = np.column_stack([np.log(totals[m]/totals[r]) for r, m in pairs])
    intervals = speedup_intervals(logs, seed, bootstrap)
    rows = [dict(reference=r, competitor=m, participants=n,
                 speedup_geomean=np.exp(logs[:, i].mean()),
                 ci_low=intervals[0, i], ci_high=intervals[1, i],
                 reference_faster_participants=int((logs[:, i]>0).sum()))
            for i, (r, m) in enumerate(pairs)]
    return pd.DataFrame(rows)


def scaling_pairwise(scaling):
    wide = scaling.pivot(index="n_rows", columns="method", values="wall_ns")
    tables = [wide.drop(columns=ref).div(wide[ref], axis=0).T
              .rename_axis(index="competitor").stack(future_stack=True)
              .rename("speedup").reset_index().assign(reference=ref)
              for ref in CURVATURE_PIPELINES if ref in wide]
    return (pd.concat(tables, ignore_index=True)[["reference", "competitor", "n_rows", "speedup"]]
            if tables else pd.DataFrame())


def summarize_scaling(trials):
    table = median_trials(trials, ["n_rows"])
    table["wall_ms"] = table.wall_ns/1e6
    table["eye_samples_s"] = 1e9*table.eye_samples/table.wall_ns
    table["peak_traced_mib"] = table.peak_traced_bytes/2**20
    rows = []
    for method, group in table.groupby("method"):
        if len(group) < 2:
            continue
        exponent = np.polyfit(np.log(group.n_rows), np.log(group.wall_ns), 1)[0]
        rows.append(dict(method=method, empirical_loglog_slope=exponent,
                         min_rows=int(group.n_rows.min()), max_rows=int(group.n_rows.max())))
    return table, pd.DataFrame(rows)
