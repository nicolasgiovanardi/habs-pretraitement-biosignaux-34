"""Paired runtime measurements, synthetic traces and benchmark provenance."""
import gc
import hashlib
import numpy as np
import pandas as pd
import platform
import time
import tracemalloc
from pathlib import Path
from src.pupillometry.clear import clean_pupil
from src.pupillometry.config import BATCH_PIPELINES, EYES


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
