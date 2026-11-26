"""Paired, single-process benchmarks of the production pupil-masking pipelines."""
import argparse
import json
import numpy as np
import os
import pandas as pd
import platform
import subprocess
import sys
import uuid
from dataclasses import asdict, replace
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from src.evaluation.reporting import write_summary
from src.experiments.efficiency.measurement import (
    SIZES, _cpu_model,
    benchmark_frame, panel_fingerprint,
    recording_order, synthetic_frame,
)
from src.experiments.efficiency.summary import (
    curvature_pairwise, scaling_pairwise, summarize_real, summarize_scaling,
)
from src.pupillometry.config import (
    AVAILABLE_PIPELINES, BATCH_PIPELINES, BENCHMARK_PIPELINES, PupilConfig, REFERENCE_CONFIG,
)
from src.pupillometry.loader import MissingOculometryError, discover_recordings, load_pupil_recording
from threadpoolctl import threadpool_info, threadpool_limits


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
                                                       "pyedflib", "threadpoolctl", "matplotlib", "statsmodels")},
                    config=asdict(config), methods=list(methods),
                    seed=seed, repeats=repeats, warmups=warmups, max_recordings=max_recordings,
                    recordings=count, participants=int(real.participants.iloc[0]) if real is not None else 0,
                    missing_oculometry_skips=len(skipped), include_pilot=include_pilot,
                    synthetic_only=synthetic_only, scaling_sizes=list(sizes), synthetic_fs_hz=200,
                    memory_tracing=memory, shard_index=shard_index, shard_count=shard_count,
                    assigned_recordings=len(paths))
    (out/"runtime_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    columns = ["method", "median_recording_wall_ms", "pooled_eye_samples_s",
               "curvature_speedup_geomean", "curvature_speedup_ci_low",
               "curvature_speedup_ci_high", "participant_mean_retained_pct"]
    write_summary(out/"runtime_report.md", "Computational efficiency benchmark",
                  f"Real recordings: {count}; participants: {metadata['participants']}; methods: {len(methods)}. "
                  "Paired single-process timings exclude loading, metrics, plotting and allocation tracing. "
                  "Raw and mask-only are controls. Speedup > 1 favors fixed three-point curvature; "
                  "pairwise CSVs include all curvature references. Intervals are conditional, not simultaneous. "
                  "Peak traced allocation is not RSS; scaling slopes are empirical. "
                  "See runtime_metadata.json for parameters and hardware.",
                  real[columns] if real is not None else None)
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
