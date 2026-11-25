# Three-pillar evaluation protocol (HABS eye data)

This protocol is **eye-stream only**. It evaluates all nine masking methods
on exactly the same CURATED BDF samples. It does not use emotion labels,
multimodal timing, or human annotations. A recording supplies pupil diameters
in millimeters, gaze in pixels and eye geometry; sample times are reconstructed
uniformly from BDF export metadata, not original acquisition timestamps.

The HABS release includes `videos/videos.csv` and 256 movie stimuli. However,
the organizers reported misalignment of the released eye stream to both other
modalities and video timestamps. Having the videos does **not** repair this
clock mismatch. Video onset-locked responses, real trial retention and emotion
decodability are therefore **excluded** from all primary metrics. Movie
brightness can also change physiological pupil size without representing a
measurement artifact.

## 1. Artifact reduction

Let `x[i]` be the original diameter and `y_m[i]` the output after method m.
An observed sample has finite `x[i]`; a retained sample has both `x[i]`
and `y_m[i]` finite. The source `t[i]` is the per-recording export time grid.

Compute absolute adjacent speed only when *both endpoints* are finite:

```text
v[i] = abs(x[i+1] - x[i]) / (t[i+1] - t[i])
threshold = median(v) + 6 * unscaled_MAD(v).
```

The same raw threshold is reused for every method on that recording-eye.

- **Residual jumps/min** (primary): count contiguous runs of
  above-threshold adjacent finite-pair edges in `y_m` and divide by
  `sum(t[i+1]-t[i])` over its valid adjacent pairs, times 60. This is
  an exposure-normalized discontinuity proxy, not sensor-artifact accuracy.
- **Raw jump-episode coverage**: of the contiguous raw above-threshold edge
  runs, fraction for which all flagged edges are interrupted by method m
  removing at least one endpoint.
- **Retained speed**: median and p95 of absolute valid-pair speed.

All methods use the same raw samples, but have *different* valid-pair exposure,
so decreasing jumps/min can reflect masking rather than true artifact removal.
The matched-retention validation experiment separately compares curvature,
speed and size ranks at 97/98/99% sample-retention targets.

## 2. Signal preservation

Because the nine methods **mask without imputation**, unchanged retained
values equal their original measurements. That identity is necessary but
uninformative about whether meaningful responses have been deleted. We
therefore use two controlled, label-free stress tests.

### A. Smooth common-binocular responses (primary for masking methods)

Find up to eight disjoint recording intervals of duration 2 seconds in which
both eyes pass the common `mask_only` criterion and original diameters
remain at least 0.25 mm within the configured valid-diameter bounds. Add a 0.25-mm raised cosine
pulse **to both pupils simultaneously**, centered in each interval. Apply
each of the nine methods to this modified recording; compare its new mask with
the same method's original mask.

- `new_pulse_rejection_pct`: new rejected observations among originally
  accepted observations in injected pulse windows.
- `pulse_peak_retention_pct`: fraction of originally accepted injected
  centers still retained.
- `amplitude_mae_mm`, `peak_time_mae_s`: absolute difference between
  injected waveform's known 0.25-mm peak and the maximum surviving injected
  difference from raw; peak-time difference from the known synthetic center.
  These quantities are defined only when surviving paired samples exist.
- Report the event/sample denominators and the number of measurable pulses.

This is a **modelled smooth change**, not proof of biological plausibility of
every waveform. It tests how often a mask removes such smooth changes.
No fake video event alignment is introduced.

### B. Held-out gap reconstruction (secondary reference protocol)

Choose up to 16 separated 100-ms and 200-ms hidden spans per eye, where
`mask_only` accepts a 250-ms guard on both sides and **all nine methods**
accept the target samples. This is a *conditional* shared clean-sample panel,
not a random sample of all artifacts.

Hide the same samples for every method. Use the same **linear interpolation**
between that method's closest surviving observations on either side, provided
each endpoint lies within 0.5 seconds of the gap edge. Score the predicted
diameter against the original observed samples:

```text
RMSE = sqrt(sum((prediction - observation)^2) / scored_samples)
MAE  = sum(abs(prediction - observation)) / scored_samples
success_pct = 100 * reconstructed_gaps / eligible_gaps
```

Do not interpret these as the nine methods' interpolation accuracy: the
interpolator is an **identical downstream reference estimator** and the test
sites have only *proxy-clean* observed targets. Errors are conditional on
reconstructability and must always be reported with `success_pct`.
If no eligible sites exist, report `NaN`, not zero error.

## 3. Data availability

- `retained_pct = 100 * retained originally finite / originally finite`.
- `rejected_observed_pct = 100 - retained_pct`.
- `output_present_fraction = final finite / all source samples`.
- `interpolated_fraction = 0` for these nine mask-only pipelines.
- `usable_2s_window_pct`: nonoverlapping, complete 2-second windows with
  at least 80% finite output samples divided by all complete windows.
- `longest_valid_run_s`, `longest_missing_run_s`: longest contiguous
  finite/nonfinite runs measured on the export time grid (sample-width
  inclusive). Not synchronized video trials.

## Aggregation and interpretation

`quality.csv` records each participant/recording/eye/method, while
`synthetic_gaps.csv` and `synthetic_pulses.csv` retain individual
experiment numerators and denominators. `comparison.csv` and
`three_pillars.csv` aggregate numerator/denominator **within participant**
before computing equally weighted participant averages. RMSE is calculated
from pooled squared errors *within participant* before averaging those
participant RMSEs. Empty denominators remain missing.

This protocol cannot establish artifact-detection sensitivity, specificity,
real-trial physiological preservation, or emotion decoding without trustworthy
external labels/timing. Pilot P001 examples do not validate population
performance. No underlying video or participant traces should be committed
or redistributed outside the HABS data agreement.

## Sources

- HABS release and video inventory:
  https://huggingface.co/datasets/HABSteam/multimodal-eeg-emotion
- Peer-reviewed journal guidance on missing/invalid pupil data, gaps,
  luminance confounds and quality verification:
  https://doi.org/10.3758/s13428-022-01957-7
  and https://doi.org/10.3758/s13428-018-1075-y

The specific pulse amplitudes, gap sizes and window coverage threshold are
**project protocol choices**, not validated physiological universals.

## Matched-retention validation

For three additional comparator masks, see [METHOD.md](METHOD.md).
The `competitor_quality.csv` file compares all methods at their declared
fixed thresholds; it is **not a matched-retention comparison**.

This note distinguishes new diagnostic code from historical results recorded on
23 November 2026. The published-in-repository results in README.md were produced
with the earlier protocol at commit
[`ffb99bcb`](https://github.com/XuananLe/habs-pretraitement-biosignaux-34/commit/ffb99bcbafeea1e7387aa0d251ee3ca556889fd8).
**Changing a validation protocol does not retroactively change its measurements.**
Re-execute the changed code on the full CURATED dataset before reporting new
coverage percentages or intervals. The included sample is not the full cohort.

### Matched-retention estimands

`src/experiments/validation.py` now writes two separately identified scopes:

- `common_triples`: the original, shared subset where the center and its
  immediate neighbors pass the common initial mask. This is a controlled
  conditional ranking comparison and retains comparability with the original
  reported protocol.
- `all_valid`: every initially valid sample is an eligible location for
  ranking. Each method can rank only those of these locations where its own
  score is defined. A participant/recording/eye/retention cell is deemed
  infeasible **for all methods** if even one method cannot achieve the target
  without assigning arbitrary priority to undefined scores.

At each scope and retention target, all three methods remove the same
number of originally finite observations, with the same baseline mask and
shared stochastic tie ordering. The size ranking still deliberately omits the
production SD gate: these are ranking comparisons, not identical deployed
pipelines. `retention_curve.csv` and `paired_differences.csv` include
`scope` and cannot be silently pooled across scopes.

### Injection stress tests

`src/experiments/validation.py` now tests isolated spikes, approximately
0.1-second steps, approximately 1-second sustained steps, and approximately
1-second smooth positive dilation pulses. All methods receive the same injected
sites within each experimental context. At most 16 locations per eye/recording
are selected in fully accepted contexts and eight in contexts with rejection
in nearby flanks but an accepted injection center.

Output contains `context`, plus both the post-injection rejection counts and
**newly** rejected counts relative to that method's original mask.
The latter are essential in preflagged contexts: otherwise a detector could be
credited for an observation it had already rejected before injection.
`injection_summary.csv` reports both kinds and does not pool contexts.
The clean-window selection remains a conditional synthetic test, and neither
injection context is an independent reference for natural sensor artifacts.

### Reconstructed timebase

The BDF + sidecar loader still estimates a *uniform export timebase*, because
per-sample acquisition timestamps are not provided in these files. It now
reports `timebase_grid_drift_s`, the difference between the exported grid
endpoint and the endpoint predicted from the sidecar's effective sample rate.
This is a **consistency diagnostic, not a bound on real timestamp error**.
The validation run writes `timing_audit.csv` for every processed recording.
The optional `--max-rate-discrepancy-pct` causes an explicit error on recordings
whose reconstructed and effective rates disagree above the specified value.
Without a specified tolerance, mismatches are reported but not excluded.

### Test execution

A separate GitHub Actions workflow executes:

```sh
python -m unittest discover -s tests -v
```

These synthetic regression tests verify score invariants, paired budgets,
separate reporting scopes, injection accounting, and strict HABS dispatch. The full HABS execution workflow remains manual.
