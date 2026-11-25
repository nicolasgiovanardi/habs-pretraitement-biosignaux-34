"""Paired, single-process benchmarks of the production pupil-masking pipelines."""
import argparse
from datetime import datetime, timezone
import hashlib
from dataclasses import asdict
import gc
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import tracemalloc
import uuid

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_info, threadpool_limits

from src.pupillometry.config import AVAILABLE_PIPELINES, BATCH_PIPELINES, BENCHMARK_PIPELINES, CURVATURE_PIPELINES, EYES, PupilConfig
from dataclasses import replace
from src.pupillometry.config import REFERENCE_CONFIG
from src.pupillometry.loader import discover_recordings, load_pupil_recording, MissingOculometryError
from src.pupillometry.clear import clean_pupil

CURVATURE = "mask_curvature"
PUPILS = [f"pupildiameter_{eye}" for eye in EYES]
SIZES = (1000, 5000, 10000, 50000, 100000, 250000)


def benchmark_frame(frame, config, rng, repeats=5, warmups=1, memory=True,
                    cleaner=clean_pupil, methods=BATCH_PIPELINES):
    """All methods receive the same unmodified frame; I/O and profiling are untimed."""
    if repeats < 1 or warmups < 1 or len(frame) < 2:
        raise ValueError("Need >=2 rows and positive repeats/warmups")
    observed = int(np.isfinite(frame[PUPILS].to_numpy()).sum())
    retained = {}
    for _ in range(warmups):
        for method in rng.permutation(methods):
            result = cleaner(frame, method, config)
            retained[method] = int(np.isfinite(result[PUPILS].to_numpy()).sum())
            del result
    rows = []
    for repeat in range(repeats):
        for order, method in enumerate(rng.permutation(methods)):
            gc.collect()
            cpu_start = time.process_time_ns()
            start = time.perf_counter_ns()
            result = cleaner(frame, method, config)
            wall = time.perf_counter_ns() - start
            cpu = time.process_time_ns() - cpu_start
            del result
            rows.append(dict(method=method, repeat=repeat, order=order,
                             rows=len(frame), eye_samples=2*len(frame),
                             observed_samples=observed, retained_samples=retained[method],
                             wall_ns=wall, cpu_ns=cpu))
    peaks = {}
    # A separate pass: allocation tracing materially changes execution time.
    # tracemalloc sees Python allocations and allocator-integrated NumPy buffers,
    # but does not measure all native allocations or process RSS.
    if memory:
        for method in rng.permutation(methods):
            gc.collect()
            tracemalloc.start()
            try:
                initial, _ = tracemalloc.get_traced_memory()
                tracemalloc.reset_peak()
                result = cleaner(frame, method, config)
                _, peak = tracemalloc.get_traced_memory()
                peaks[method] = max(0, peak-initial)
                del result
            finally:
                tracemalloc.stop()
    for row in rows:
        row["peak_traced_bytes"] = peaks.get(row["method"], np.nan)
    return rows


def synthetic_frame(n, seed=42, fs=200):
    """Fixed-rate synthetic prefix panel, not an empirical artifact distribution."""
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=float)/fs
    shared = 4 + .3*np.sin(2*np.pi*.21*t) + .12*np.sin(2*np.pi*.07*t)
    data = {"time_s": t}
    for eye in EYES:
        x = shared + rng.normal(0, .035, n)
        x[::173] += .65
        x[89::293] -= .65
        x[np.arange(n)%1201 < 12] = np.nan
        data[f"pupildiameter_{eye}"] = x
    return pd.DataFrame(data)


def recording_order(paths, rng):
    """Shuffle participants and within-person recordings; visit one per round."""
    groups = {}
    for path in sorted(paths):
        groups.setdefault(path.parent.name, []).append(path)
    ids = rng.permutation(sorted(groups))
    groups = {p: list(rng.permutation(groups[p])) for p in ids}
    return [groups[p][i] for i in range(max(map(len, groups.values()), default=0))
            for p in ids if i < len(groups[p])]


def median_trials(trials, keys):
    return trials.groupby([*keys, "method"], as_index=False).agg(
        wall_ns=("wall_ns", "median"), cpu_ns=("cpu_ns", "median"),
        eye_samples=("eye_samples", "first"),
        observed_samples=("observed_samples", "first"),
        retained_samples=("retained_samples", "first"),
        peak_traced_bytes=("peak_traced_bytes", "first"))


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
    rng = np.random.default_rng(seed)
    n = len(times)
    draws = rng.integers(0, n, size=(bootstrap, n)) if n > 1 else None
    result = []
    for method in methods:
        r = per_recording[per_recording.method.eq(method)]
        p = totals[totals.method.eq(method)]
        log_ratio = np.log(ratios[method].to_numpy())
        ci = (np.exp(np.quantile(log_ratio[draws].mean(axis=1), [.025, .975]))
              if draws is not None else [np.nan, np.nan])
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
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n, size=(bootstrap, n)) if n > 1 else None
    rows = []
    for reference in CURVATURE_PIPELINES:
        if reference not in totals:
            continue
        for method in totals.columns:
            if method == reference:
                continue
            log_ratio = np.log((totals[method]/totals[reference]).to_numpy())
            ci = (np.exp(np.quantile(log_ratio[draws].mean(axis=1), [.025,.975]))
                  if draws is not None else [np.nan,np.nan])
            rows.append(dict(reference=reference, competitor=method,
                             participants=n, speedup_geomean=np.exp(log_ratio.mean()),
                             ci_low=ci[0], ci_high=ci[1],
                             reference_faster_participants=int((log_ratio>0).sum())))
    return pd.DataFrame(rows)


def scaling_pairwise(scaling):
    wide = scaling.pivot(index="n_rows", columns="method", values="wall_ns")
    rows = []
    for reference in CURVATURE_PIPELINES:
        if reference not in wide:
            continue
        for method in wide.columns:
            if method == reference:
                continue
            for n, ratio in (wide[method]/wide[reference]).items():
                rows.append(dict(reference=reference, competitor=method,
                                 n_rows=n, speedup=ratio))
    return pd.DataFrame(rows)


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


def _cpu_model():
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            key, _, value = line.partition(":")
            if key.strip() in {"model name", "Hardware"} and value.strip():
                return value.strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def panel_fingerprint(per_recording):
    """Hash the recording inventory and counts, not the underlying signal values."""
    if per_recording is None:
        return None
    cols = ["participant", "recording", "eye_samples", "observed_samples"]
    panel = per_recording.loc[per_recording.method.eq(CURVATURE), cols].sort_values(cols[:2])
    return hashlib.sha256(panel.to_csv(index=False).encode("utf-8")).hexdigest()


def run_benchmark(data_dir, out_dir, *, max_recordings=40, repeats=5,
                  warmups=1, seed=42, sizes=SIZES, memory=True, include_pilot=False,
                  synthetic_only=False, original_only=False,
                  five_point_mad_multiplier=None, include_five_point=False,
                  shard_index=0, shard_count=1):
    started_utc = datetime.now(timezone.utc).isoformat()
    run_id = uuid.uuid4().hex
    data, out = Path(data_dir).resolve(), Path(out_dir).resolve()
    if data == out or data in out.parents:
        raise ValueError("Output must be outside dataset")
    if max_recordings < 0 or repeats < 1 or warmups < 1 or len(sizes) < 2 or min(sizes) < 10:
        raise ValueError("Invalid recording count, repeats, warmups or scaling sizes")
    if len(set(sizes)) != len(sizes):
        raise ValueError("Scaling sizes must be distinct")
    if not 0 <= shard_index < shard_count:
        raise ValueError("Shard index must be in [0, shard count)")
    if shard_count > 1 and (max_recordings or synthetic_only):
        raise ValueError("Sharding requires an uncapped real-recording panel")
    rng = np.random.default_rng(seed)
    config = PupilConfig() if original_only else REFERENCE_CONFIG
    methods = BATCH_PIPELINES if original_only else BENCHMARK_PIPELINES
    if include_five_point or five_point_mad_multiplier is not None:
        if original_only:
            raise ValueError("Five-point timing is incompatible with --original-only")
        config = replace(config, curvature5_mad_multiplier=five_point_mad_multiplier)
        five = AVAILABLE_PIPELINES[11:] if five_point_mad_multiplier is not None else AVAILABLE_PIPELINES[11:13]
        methods = (*methods, *five)
    rows, scaling_rows, skipped = [], [], []
    if synthetic_only:
        paths = []
    else:
        paths = discover_recordings(data, "CURATED")
        if not include_pilot:
            paths = [p for p in paths if p.parent.name not in {"P001", "P002", "P004", "P047"}]
        paths = recording_order(paths, rng)
        paths = paths[shard_index::shard_count]
        if not paths:
            raise ValueError("No selected recordings; use --include-pilot for the bundled sample")
    count = 0
    out.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        pools = threadpool_info()
        for path in paths:
            try:
                rec = load_pupil_recording(path)
            except MissingOculometryError as exc:
                skipped.append(dict(recording=path.stem, reason=str(exc)))
                continue
            measurements = benchmark_frame(rec.samples, config, rng, repeats, warmups, memory, methods=methods)
            rows.extend(dict(participant=rec.participant, recording=path.stem,
                             task=rec.task, **row) for row in measurements)
            count += 1
            if max_recordings and count >= max_recordings:
                break
        if not synthetic_only and not count:
            raise RuntimeError("No recordings with oculometry were benchmarked")
        # A single generated trace gives exactly nested input prefixes across sizes.
        frame = synthetic_frame(max(sizes), seed)
        for n in sorted(sizes):
            measurements = benchmark_frame(frame.iloc[:n].copy(), config, rng, repeats, warmups, memory, methods=methods)
            scaling_rows.extend(dict(n_rows=n, **row) for row in measurements)
    real = per_recording = None
    if rows:
        trials = pd.DataFrame(rows)
        trials.to_csv(out/"runtime_trials.csv", index=False)
        real, per_recording, speedups = summarize_real(trials, seed, methods=methods)
        real.to_csv(out/"runtime_summary.csv", index=False)
        per_recording.to_csv(out/"runtime_recordings.csv", index=False)
        speedups.to_csv(out/"runtime_participant_speedups.csv", index=False)
        curvature_pairwise(per_recording, seed).to_csv(out/"runtime_curvature_pairwise.csv", index=False)
    trials = pd.DataFrame(scaling_rows)
    trials.to_csv(out/"scaling_trials.csv", index=False)
    scaling, slopes = summarize_scaling(trials)
    scaling.to_csv(out/"scaling_summary.csv", index=False)
    slopes.to_csv(out/"scaling_slopes.csv", index=False)
    scaling_pairwise(scaling).to_csv(out/"scaling_curvature_pairwise.csv", index=False)
    pd.DataFrame(skipped, columns=["recording", "reason"]).to_csv(out/"runtime_skipped.csv", index=False)
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"],
                                         text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    metadata = dict(run_id=run_id, started_utc=started_utc,
                    real_panel_sha256=panel_fingerprint(per_recording),
                    python=sys.version, platform=platform.platform(), cpu=platform.processor(),
                    logical_cpus=os.cpu_count(), cpu_model=_cpu_model(),
                    threadpools=pools, git_commit=commit,
                    versions={p: version(p) for p in ("numpy", "pandas", "scipy",
                                                       "pyedflib", "threadpoolctl", "matplotlib")},
                    config=asdict(config), methods=list(methods),
                    seed=seed, repeats=repeats, warmups=warmups, max_recordings=max_recordings,
                    recordings=count, participants=int(real.participants.iloc[0]) if real is not None else 0,
                    missing_oculometry_skips=len(skipped), include_pilot=include_pilot,
                    synthetic_only=synthetic_only, scaling_sizes=list(sizes), synthetic_fs_hz=200,
                    memory_tracing=memory, shard_index=shard_index, shard_count=shard_count,
                    assigned_recordings=len(paths))
    (out/"runtime_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    lines = ["# Computational efficiency benchmark", "",
             f"Real recordings: {count}; participants: {metadata['participants']}.",
             "Single-process warm pipeline timings; all methods use identical inputs and output schemas.",
             "Loading, metrics, figures and memory tracing are outside the timed region.",
             "Raw and blink/range-only are controls, not equivalent artifact detectors.",
             f"Methods: {len(methods)}; MAD multiplier: {config.curvature_mad_multiplier:g}; "
             f"quantile: {config.curvature_quantile:g}; five-point MAD multiplier: "
             f"{config.curvature5_mad_multiplier}.",
             "The main speedup column retains fixed curvature as reference; pairwise CSVs include all curvature variants.", ""]
    if real is not None:
        lines += ["| Method | Median ms | Eye samples/s | Curvature speedup (95% CI) | Retained % |",
                  "| --- | ---: | ---: | ---: | ---: |"]
        for r in real.itertuples():
            lines.append(f"| {r.method} | {r.median_recording_wall_ms:.3f} | "
                         f"{r.pooled_eye_samples_s:.0f} | {r.curvature_speedup_geomean:.3f} "
                         f"[{r.curvature_speedup_ci_low:.3f}, {r.curvature_speedup_ci_high:.3f}] | "
                         f"{r.participant_mean_retained_pct:.3f} |")
        lines += ["", "Speedup > 1 favors curvature; only intervals entirely above 1",
                  "support faster execution in this benchmark. Intervals are paired participant",
                  "bootstrap percentiles, conditional on the sampled recordings; not simultaneous."]
    lines += ["", "Peak traced allocation is not process RSS. Scaling slopes describe the",
              "measured synthetic prefix sizes, not proofs of asymptotic complexity.",
              "Runtime depends on hardware, software, and input; quality is evaluated separately.",
              "No fastest-method claim is assumed in advance."]
    (out/"runtime_report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--max-recordings", type=int, default=40, help="Successful recordings; 0 means all")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sizes", type=int, nargs="+", default=SIZES)
    parser.add_argument("--no-memory", dest="memory", action="store_false")
    parser.add_argument("--include-pilot", action="store_true")
    parser.add_argument("--synthetic-only", action="store_true")
    parser.add_argument("--include-five-point", action="store_true",
                        help="Also time five-point fixed and quantile; MAD requires its multiplier")
    parser.add_argument("--five-point-mad-multiplier", type=float,
                        help="Include five-point methods at the independently selected MAD multiplier")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--original-only", action="store_true",
                        help="Benchmark the original nine methods only")
    args = parser.parse_args()
    metadata = run_benchmark(**vars(args))
    print(f"Benchmarked {metadata['recordings']} recordings; results in {args.out_dir}")


if __name__ == "__main__":
    main()
