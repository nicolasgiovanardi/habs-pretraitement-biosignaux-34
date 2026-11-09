"""Resolution-dependent MI between paired raw and processed pupil diameters.

Fixed bins avoid unbounded continuous identity MI. Estimates describe common
observed samples, not all information in the time series or gap reconstruction.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import mutual_info_score

from .config import EYES, PIPELINES, PupilConfig, SignalInformationConfig
from .preprocessing import _clean_eye


def _paired_rows(times, signals, config):
    grid = np.arange(times[0], times[-1], config.sample_spacing_s)
    rows = np.unique(np.searchsorted(times, grid))
    rows = rows[rows < len(times)]
    finite = {p: np.isfinite(values[rows]) for p, values in signals.items()}
    selected = rows[np.logical_and.reduce(list(finite.values()))]
    available = len(selected)
    if available > config.max_pairs:
        selected = selected[np.linspace(0, available - 1, config.max_pairs).astype(int)]
    counts = {"candidate_samples": len(rows), "available_common_pairs": available,
              "n_pairs": len(selected),
              "common_pair_fraction": available / len(rows) if len(rows) else 0.0}
    coverage = {p: values.mean() if len(values) else 0.0 for p, values in finite.items()}
    return selected, counts, coverage


def _binned_mi(x, y):
    return float(mutual_info_score(x, y) / np.log(2))


def _shift_reference(x, y, config):
    margin = max(1, int(np.ceil(config.min_shift_s / config.sample_spacing_s)))
    shifts = np.arange(margin, len(y) - margin + 1)
    if len(shifts) > config.max_surrogates:
        shifts = np.random.default_rng(config.seed).choice(shifts, config.max_surrogates, replace=False)
    return np.array([_binned_mi(x, np.roll(y, shift)) for shift in shifts])


def _paired_score(raw, processed, width, config):
    x = np.floor(raw / width).astype(np.int64)
    y = np.floor(processed / width).astype(np.int64)
    observed = _binned_mi(x, y)
    reference = _shift_reference(x, y, config)
    mean = reference.mean() if len(reference) else np.nan
    return {"mi_bits": observed,
            "surrogate_mean_bits": mean,
            "surrogate_q025_bits": np.quantile(reference, 0.025) if len(reference) else np.nan,
            "surrogate_q975_bits": np.quantile(reference, 0.975) if len(reference) else np.nan,
            "n_surrogates": len(reference),
            "constant_raw": bool(np.ptp(x) == 0)}


def raw_processed_information(recording, config=PupilConfig(),
                              information_config=SignalInformationConfig(), pipelines=PIPELINES):
    """Compare workflows on identical, finite per-eye samples at fixed mm bins.

    No clipping is applied. Coarse sampling reduces computation, not temporal
    dependence. Shift controls are descriptive, not tests of independence.
    """
    if not pipelines or len(set(pipelines)) != len(pipelines) or any(p not in PIPELINES for p in pipelines):
        raise ValueError("Need distinct known preprocessing workflows")
    times = recording.samples.time_s.to_numpy()
    results = []
    for eye in EYES:
        raw = recording.samples[f"pupildiameter_{eye}"].to_numpy(dtype=float)
        signals = {p: _clean_eye(times, raw, p, config)[0] for p in pipelines}
        signals["reference_raw"] = raw
        rows, counts, coverage = _paired_rows(times, signals, information_config)
        for pipeline in pipelines:
            for width in information_config.bin_widths_mm:
                row = {"participant": recording.participant, "recording": recording.path.stem,
                       "task": recording.task, "eye": eye, "pipeline": pipeline,
                       "bin_width_mm": width, **counts,
                       "sample_spacing_s": information_config.sample_spacing_s,
                       "pipeline_finite_fraction": coverage[pipeline],
                       "mi_bits": np.nan,
                       "status": "ok" if len(rows) >= information_config.min_pairs else "too_few_pairs"}
                if row["status"] == "ok":
                    row.update(_paired_score(raw[rows], signals[pipeline][rows], width, information_config))
                results.append(row)
    return pd.DataFrame(results)
