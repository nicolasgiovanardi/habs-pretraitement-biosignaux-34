"""Response fidelity on aligned, baseline-corrected trusted reference traces.

Related papers:
- Amiot et al. (2024), PupilMetrics: a support system for preprocessing of
  pupillometric data and extraction of outcome measures. Comparison with manual
  outcomes motivates reference validation: https://doi.org/10.1038/s41598-024-79920-z
- Mathôt et al. (2018), Safe and sensible preprocessing and baseline correction
  of pupil-size data: https://doi.org/10.3758/s13428-017-1007-2
  Motivates checking baseline effects before interpreting response fidelity.
- Mathôt & Vilotijević (2023), Methods in cognitive pupillometry: Design,
  preprocessing, and statistical analysis: https://doi.org/10.3758/s13428-022-01957-7
  Motivates preserving and inspecting task-evoked responses.

Our amplitude/latency error definitions are project choices, not PupilMetrics
replications. Callers supply trusted responses and baselines. Synthetic-gap
MAE/RMSE in reconstruction.py test interpolation against noisy observations;
they do not independently validate physiological response preservation.
"""

import numpy as np
from sklearn.metrics import mean_absolute_error, root_mean_squared_error


def response_errors(time_s, reference, processed):
    """Measure positive peak dilation and latency in a caller-selected window.

    Inputs must share timestamps and units (seconds, mm). Reference must be
    independently trusted or synthetic; raw video responses are not ground truth.
    Baseline subtraction and the response window are the caller's responsibility.
    """
    t, ref, out = (np.asarray(x, dtype=float) for x in (time_s, reference, processed))
    if t.ndim != 1 or ref.shape != t.shape or out.shape != t.shape or len(t) < 2:
        raise ValueError("Need at least two aligned one-dimensional response samples")
    if not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError("Response times must be finite and strictly increasing")
    if not np.isfinite(ref).all() or not np.isfinite(out).all():
        raise ValueError("Response window must have complete reference and processed values")
    amplitude = ref.max()
    unique_peaks = np.count_nonzero(ref == amplitude) == np.count_nonzero(out == out.max()) == 1
    return {"mae_mm": mean_absolute_error(ref, out),
            "rmse_mm": root_mean_squared_error(ref, out),
            "response_amplitude_error_pct": (100 * abs(out.max() - amplitude) / amplitude
                                              if amplitude > 0 else np.nan),
            "peak_latency_error_ms": (1000 * abs(t[np.argmax(out)] - t[np.argmax(ref)])
                                      if amplitude > 0 and out.max() > 0 and unique_peaks else np.nan),
            "status": "ok" if amplitude > 0 and out.max() > 0 and unique_peaks else "undefined_peak"}
