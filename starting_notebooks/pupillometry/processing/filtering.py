"""SciPy zero-phase Butterworth filtering within finite runs."""

import numpy as np
import warnings
from scipy.signal import butter, sosfiltfilt

from .gaps import runs

FILTER_PADLEN = 9


def lowpass(t, x, cutoff_hz):
    fs = 1 / np.median(np.diff(t))
    if not 0 < cutoff_hz < fs / 2:
        raise ValueError("Low-pass cutoff must be between zero and Nyquist")
    result = x.copy()
    sos = butter(2, cutoff_hz, fs=fs, output="sos")
    skipped = 0
    for start, stop in runs(np.isfinite(result)):
        if stop - start > FILTER_PADLEN:
            result[start:stop] = sosfiltfilt(sos, result[start:stop], padlen=FILTER_PADLEN)
        else:
            skipped += stop - start
    if skipped:
        warnings.warn(f"Low-pass skipped {skipped} finite samples in runs <= {FILTER_PADLEN} samples",
                      RuntimeWarning, stacklevel=2)
    return result
