# Residual gaze association after CLEAR

This optional experiment addresses the limitation discussed in the report:
gaze-dependent measurement distortions may remain in CLEAR's retained samples
(Hayes & Petrov, 2016). It does not modify CLEAR, its selected configuration,
or its rejection mask.

## Protocol

For each recording-eye in CURATED emotion-video recordings, use the original
reconstructed time grid and CLEAR output.

1. Split each recording into temporal halves. Center and scale gaze x/y using
   only the first half; use the features u, u², v, v².
2. Within the training half, remove slow drift from both the pupil and features
   with the same centered five-second rolling mean on common finite support.
   The linear filter permits a consistent additive regression; unlike the
   previous centered median over the whole recording, it never crosses the
   train/test boundary. Fit OLS with an intercept, excluding undefined and
   rank-deficient fits.
3. Apply the fitted gaze term (centered on the training features) to original
   retained test-half diameters at native rate. Missing gaze leaves the pupil
   unchanged; previously rejected values remain missing.
4. Compute paired descriptive metrics on the second half. Any detrending
   for evaluation is performed independently within the test half.

The split validates only the optional correction conditional on the
full-recording CLEAR mask; it is not an independent validation of CLEAR.
The regression assumes the fitted gaze association transfers across halves.

## Outputs and interpretation

- `gaze_r2_*`: descriptive test-half association after independent
  detrending of the pupil and gaze covariates.
- `gaze_r2_raw_*`: corresponding association for original-resolution
  undetrended pupil values.
- `variance_reduction_pct`: 100 × (1 − Var(corrected)/Var(CLEAR)) on
  identical finite raw test samples. Negative values indicate increased
  variance. This is not the variance of the predicted component.
- `roughness_*` and `lr_r_*`: native-grid median absolute adjacent
  difference and left-right correlation; context, not accuracy endpoints.
- `clear_retained_pct`: CLEAR retention, unchanged by correction.
- `corrected_samples`, `analysis_rate_hz`: correction support and grid audit.

The runner saves per-recording-eye rows and participant-balanced summaries:
pair finite outcomes, average recording-eyes within participant, then take
medians across participants. Each participant contributes once per metric.
Wins for lower gaze association are participant-level; no direction of
improvement is assumed for roughness or binocular correlation.

## Run

```sh
python -m src.experiments.gaze_residual /data out/gaze_residual --n-jobs 8
```

On HABS, explicitly select `RUN = "gaze_residual"` in `process.py`.
The default workflow remains `calibrated_robustness`.

## Limits

Gaze and genuine physiology can co-vary, and lower R² is not evidence of
greater measurement accuracy. Fitting in one temporal block and evaluating
in another does not identify artifact causation or guarantee preservation
of physiology. The optional correction modifies retained values, whereas
CLEAR preserves them. Neither a calibrated correction nor a cohort result
is claimed from this code alone.
