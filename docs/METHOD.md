# Pupil masking methods

> **Blink-mask version 2:** All current workflows use corrected elapsed-time
> gap merging and a nonzero finite-difference quantile. Historical results
> and operating-point calibration used the earlier mask. The old fixed
> cutoff 0.293 mm, quantile 0.977 and three-point MAD multiplier 8 are retained
> as reference settings, not revalidated by this code change. See
> [BLINK_MASK.md](BLINK_MASK.md) for the exact behavior and rerun requirements.

All variants share the range/nonfinite/blink mask. Speed-MAD rejects samples
with excessive neighboring dilation speed; size z-score flags extreme
within-recording diameters when variance is sufficiently high. Robust LOESS
uses two-pass local-linear fitting and rejects large deviations. The
Kret-inspired variant applies speed rejection, margin padding, trend filtering,
and isolated-island removal. It is **not** the complete published reconstruction
pipeline. All nine methods are compared at fixed parameters and different
retention rates; no matched-retention or ground-truth superiority claim follows.

Curvature flags residuals above 0.293 mm from the timestamp-weighted line
between adjacent observations. Binocular disagreement scores departure from
the local median of left-minus-right diameter and attributes each flag to the
eye with the larger absolute interpolation residual, subject to a margin.
