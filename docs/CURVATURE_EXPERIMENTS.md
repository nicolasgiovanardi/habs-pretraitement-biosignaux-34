# Curvature ablation and scaling protocol

> **Blink-mask version 2:** All current workflows use corrected elapsed-time
> gap merging and a nonzero finite-difference quantile. Historical results
> and operating-point calibration used the earlier mask. The old fixed
> cutoff 0.293 mm, quantile 0.977 and three-point MAD multiplier 8 are retained
> as reference settings, not revalidated by this code change. See
> [BLINK_MASK.md](BLINK_MASK.md) for the exact behavior and rerun requirements.

The production curvature detector is unchanged:

```text
C[i] = abs(x[i] - linear_interpolation(x[i-1], x[i+1], t[i]))
reject if C[i] > 0.293 mm
```

Run with:

```bash
python -m starting_notebooks.pupillometry.curvature_experiments DATA OUT
```

The command excludes pilot participants P001/P002/P004/P047 by default.
Use `--include-pilot` only for smoke tests. It does not use videos, emotion
labels, or intermodal alignment.

## 1. Threshold sensitivity

Evaluate 0.05, 0.10, 0.15, 0.20, 0.293, 0.40, 0.60 and 0.80 mm.
For every recording-eye report observed retention, score eligibility, raw
jump-episode coverage and residual jumps/min. The jump threshold is fixed
from the unprocessed raw trace as median speed + 6 unscaled MAD.

## 2. Sampling-rate robustness

Split the baseline-valid signal into contiguous runs, anti-alias and resample
each run to 50, 75, 100, 125 and 150 Hz (only rates below the original are used).
Compare the fixed 0.293-mm threshold with the approximate smooth-curvature
scaling rule:

```text
threshold(f) = 0.293 * (f_original / f_target)^2
```

For each rate report the fraction of eligible resampled curvature scores
exceeding threshold, detection of a 1.0-mm, 50-ms synthetic step, and rejection
of samples in a smooth 0.25-mm, 2-second synthetic pulse.
This is a numerical sensitivity experiment on the reconstructed export time
grid. The inverse-square scaling is motivated by the second-difference
approximation for smooth signals; it is not expected to preserve impulse
detection or step response.

## 3. Artifact amplitude and duration

Inject positive and negative isolated impulses, finite steps, ramps and
two-cycle oscillations at baseline-valid sites whose surrounding curvature
scores are below the production threshold. Amplitudes are 0.05, 0.10, 0.20,
0.293, 0.40, 0.50, 0.75 and 1.00 mm. Step/ramp/oscillation durations are
25, 50, 100, 250 and 500 ms; impulses occupy one sample.

Report event detection (new threshold crossings in the event plus its
100-ms flanks), center loss, fraction of affected samples rejected and
collateral rejection in the flanks. These are synthetic sensitivity probes,
not natural-artifact labels.

## 4. Neighborhood-size ablation

For 3, 5, 7 and 9 total points, predict the center from a least-squares line
fit to the surrounding points with the center excluded. Actual timestamps are
used. The three-point case is exactly the production interpolation residual.
All window variants are evaluated on the same centers valid for the 9-point
window and at 97%, 98% and 99% matched observed-sample retention. Report jump
coverage and residual jumps/min. This isolates neighborhood size under a
linear local model; it does not test higher polynomial degrees.

## 5. Noise and missingness

Independently perturb baseline-valid signals with Gaussian noise at 0%, 1%,
2%, 5% and 10% of within-recording pupil standard deviation; random missingness
at 1%, 5%, 10% and 20%; and one contiguous missing block of 50, 100, 200 or
500 ms. Use three deterministic replicates by default. Report score eligibility,
additional curvature rejection among available samples, and retained fraction
of originally baseline-valid samples. "Additional rejection" is not a false
positive rate because no natural-artifact ground truth exists.

## 6. Participant-level threshold generalization

Split participant IDs deterministically into 70% development and 30% held-out
groups. For each development participant, compute the 97.7th percentile of
their eligible curvature scores; the global calibrated threshold is the median
of those participant thresholds. Evaluate held-out participants using both
the frozen global threshold and the fixed 0.293-mm threshold.

Also report a participant-specific 97.7th-percentile threshold as an
unsupervised within-participant calibration reference. This uses that
participant's own score distribution and is not a strictly held-out estimate.
The 97.7% target refers to eligible curvature scores, not total raw-sample
retention. No thresholds are automatically selected or written back to
production configuration.

## 7. Cohort-size scaling

Aggregate the fixed 0.293-mm results within participant, then repeatedly
subsample participants without replacement at sizes 25, 50, 100, 150, 200,
250, 300 and 350 (plus the available cohort size). Report the mean and
2.5th/97.5th percentiles of subset means for retention, jump coverage and
residual jumps/min. These intervals describe subset-estimate stability under
the observed cohort; they are not external validation confidence intervals.

## Aggregation

Threshold sensitivity, neighborhood ablation and sampling-rate outputs retain
recording-eye rows. Artifact-injection and noise/missingness outputs aggregate
within participant and eye across recordings by summing event/sample counts
first and recomputing percentages from those denominators. Threshold calibration
and generalization are participant-level; cohort-size scaling resamples
participants, not recordings or samples.

## Outputs

- curvature_threshold_sensitivity.csv
- curvature_sampling_rate.csv
- curvature_amplitude_duration.csv
- curvature_neighborhood_ablation.csv
- curvature_noise_missingness.csv
- curvature_threshold_calibration.csv
- curvature_threshold_generalization.csv
- curvature_cohort_scaling.csv
- curvature_experiment_metadata.json
- curvature_experiments.md

The production method remains fixed at 0.293 mm. All metrics use the BDF
export time grid, not recovered hardware timestamps. Raw-speed jumps are
discontinuity proxies, not independently labeled artifacts.
