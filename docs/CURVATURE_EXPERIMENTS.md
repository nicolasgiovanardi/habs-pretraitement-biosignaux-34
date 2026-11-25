# Curvature ablation and scaling protocol


The production curvature detector is unchanged:

```text
C[i] = abs(x[i] - linear_interpolation(x[i-1], x[i+1], t[i]))
reject if C[i] > 0.293 mm
```

Run with:

```bash
python -m src.pupillometry.experiments.curvature_experiments DATA OUT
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

## Three-point adaptive calibration


The existing fixed 0.293-mm detector and all nine original batch methods
remain unchanged. Two optional methods are available through clean_eye and
clean_pupil:

- mask_curvature_quantile: tau = empirical Q_0.977(C).
- mask_curvature_mad: tau = median(C) + lambda * median(abs(C - median(C))).

Here C is the original absolute timestamp-weighted three-point residual
computed only on finite triples surviving the common blink/range mask.
The threshold is estimated separately for each recording and eye, with strict
C > tau rejection, no interpolation, no Gaussian model and no 1.4826 factor.
The quantile is an exploratory comparator motivated by the prior 97.7%
retention operating point; it controls the proportion of eligible scores
above the cutoff, not total observed-sample retention. Ties matter.
Unlike the earlier participant-pooled quantile experiment, this variant
uses only the current recording-eye. It is offline unsupervised adaptation,
not an independently labeled test or streaming threshold. MAD adaptation
does not fix the rejection budget.

A minimum of 40 finite scores is required. If there are too few scores,
the MAD is numerically degenerate (<=1e-12 mm), or the estimated threshold
is nonfinite or numerically zero, use the original fixed cutoff and report
the fallback status. This is a safeguard, not a physiological noise floor.
The configurable default lambda=6 remains exploratory for generic calls.
The historical HABS development experiment (old mask) selected lambda=8; frozen_config()
in frozen_curvature.py uses that value for the joint comparison and efficiency workflows. The calibration runner never overwrites production settings.

### Experiment

python -m src.pupillometry.experiments.adaptive_experiments DATA OUT --n-jobs 3

The four original pilot participants are excluded by default. Participants
with an eye stream are split deterministically 70/30, seed 42. A one-participant
smoke run is development only. Because aggregate results for the cohort
were previously examined, the split is retrospective, not a pristine
external validation set. Use --include-pilot --max-recordings 1 for the
bundled example. No video or emotion timestamps are used.

The development grid is lambda in {2,3,4,6,8,12,16,24,32}. Compare fixed
and quantile controls on the same recordings. For each eye, select up to
eight disjoint sites that pass the common mask and the original fixed
curvature threshold throughout the guard interval, with diameter headroom.
Use identical sites for all candidate thresholds. Independently inject
signed 0.5/1.0-mm single-sample spikes, 100-ms steps, and positive 0.25-mm
two-second raised-cosine smooth pulses. Sites and signs are deterministic;
small site counts may not include every sign/amplitude. Rerun baseline
masking, score computation and threshold estimation on the entire modified
recording separately for each probe. The pulse is applied to one eye at a
time because the methods act independently. Probes are proxy-clean,
conditional synthetic challenges, not natural artifact labels.

Report spike-center newly rejected count divided by all injected sites
(including those initially rejected by a candidate), initial center
acceptance, step events with any newly rejected affected sample, affected
step-sample rejection, and new pulse rejection among originally retained
pulse samples. Also report total pulse rejection over the common pulse
panel so pre-existing rejection is visible. These are different denominators.
Retention, raw jump-episode coverage, residual episodes/min and usable
two-second windows follow the existing eye-only protocol.

Pool numerators and denominators over recordings and eyes within participant,
then average participant rates equally, retaining the count of participants
with defined metrics. Select the lambda that maximizes development synthetic
spike-center detection, subject to mean observed retention >=97% and mean
incremental smooth-pulse rejection <=0.1%. Break ties by higher jump
coverage, then larger lambda. The constraints are declared project choices,
not physiological constants. Both are configurable on the CLI. If no
candidate is feasible, report no selection rather than relax constraints.

Freeze the selected multiplier before evaluating held-out participants;
compare fixed, quantile and selected MAD. If no MAD candidate satisfies the
development constraints, report the predefined default multiplier as a separate
uncalibrated reference. Re-estimate local thresholds on each input
recording-eye without using labels or tuning lambda on the held-out set.
Report paired participant bootstrap differences versus fixed (4000 replicates,
pointwise 95% intervals). Missing denominators are undefined, not zero.
The synthetic probe selection and prior cohort exposure limit interpretation.

### Outputs

- adaptive_development_recordings.csv, adaptive_development_participants.csv,
  adaptive_development_summary.csv: all development candidates.
- adaptive_calibration.csv: grid, feasibility, calibration metrics.
- adaptive_heldout_recordings.csv, adaptive_heldout_participants.csv,
  adaptive_heldout_summary.csv: held-out results, when available.
- adaptive_paired_differences.csv: paired differences versus fixed.
- adaptive_split.csv, adaptive_skipped.csv, adaptive_metadata.json,
  adaptive_report.md.

The separate experiment isolates threshold adaptation; the three-point
operator is unchanged. Five-point/adaptive joint performance is not
established by this experiment. The updated efficiency benchmark includes
both adaptive variants at frozen HABS operating points, with --original-only
for the historical nine-method panel.

## Joint three/five-point comparison


A five-point stencil uses the center and four neighbors (two on either
side). Fit a local least-squares line to the neighbors, then score the
absolute residual at the center. On a uniform grid the prediction is the
mean of the four neighbors. On irregular grids use the actual local times.
All five samples must survive the common mask and be finite. No missing
neighbor is bridged and no rejected sample is imputed. The original
three-point method and nine-method batch are unchanged.

Run:

    python -m src.pupillometry.experiments.joint_curvature DATA OUT --n-jobs 3

HABS entrypoint: RUN = "joint_curvature". Exclude original pilot participants
by default, use the original 70/30 participant split and seed 42. A one-person
smoke run with --include-pilot --max-recordings 1 has no held-out results.
The cohort was previously examined; this is retrospective, not external.

Compare three-point fixed 0.293 mm, quantile 0.977 and MAD multiplier 8
against five-point fixed 0.293 mm (same absolute cutoff diagnostic, not a
calibrated five-point operating point), quantile 0.977 and a separately
calibrated MAD multiplier. Reuse the original MAD grid and select on
development participants only: maximize incremental spike-center detection
subject to participant mean retention >=97% and incremental smooth-pulse
loss <=0.1%; break ties by higher jump coverage then larger multiplier.
If no candidate is feasible, omit five-point MAD from evaluation.
The three-point MAD multiplier is frozen from the completed HABS study.
The five-point fallback remains the numerical 0.293-mm cutoff when the
adaptive threshold degenerates; report fallback counts. No automatic
production promotion.

All candidates use identical raw inputs, baseline masks and proxy-clean
probe sites (chosen with the original fixed three-point detector, not
candidate-specific acceptance). Rerun baseline masks and adaptive thresholds
after each perturbation. Add the newly rejected samples among initially
retained neighbors at offsets -2,-1,+1,+2 of injected spikes as a collateral
loss metric; all candidates share these positions. Score eligibility is
finite stencil scores divided by observed samples. Five-point neighborhoods
can lose eligibility near gaps without rejecting those centers: retention
alone is not detection opportunity. The prior matched-retention ablation
restricted scores to common support; this experiment measures deployed
eligibility and retention, not exact matched budgets.

Use equal participant weights after pooling counts. Evaluate paired effects
of five minus three within each policy (fixed, quantile, MAD). Compute
pointwise percentile and BCa bootstrap intervals, approximate simultaneous
bands on complete-case participants, and Holm-adjusted paired t tests
across the available policy contrasts within metric. Retention NI, TOST
and joint jump-coverage superiority/retention NI use the same exploratory
0.5 pp margin and Holm across policy contrasts within test family.
The interval and test limitations in UNCERTAINTY.md apply. Synthetic probes
and raw jump proxies are not natural artifact labels.

Outputs: joint_development_{recordings,participants,summary}.csv,
joint_five_point_calibration.csv, joint_heldout_{recordings,participants,summary}.csv,
joint_intervals.csv, joint_paired_contrasts.csv, joint_retention_tests.csv,
joint_split.csv, joint_skipped.csv, joint_metadata.json and joint_report.md.

The five-point production methods are mask_curvature5, mask_curvature5_quantile
and mask_curvature5_mad. The last requires an explicit
PupilConfig(curvature5_mad_multiplier=selected_value); it never silently
uses the three-point lambda. After selecting lambda, the existing efficiency
runner can time all 14 methods on the same panel:

    python -m src.pupillometry.benchmarks.efficiency DATA OUT \
        --five-point-mad-multiplier SELECTED_VALUE

Without that flag the existing eleven-method panel is unchanged.

## Joint robustness


Run the three additional robustness experiments after joint calibration:

    python -m src.pupillometry.experiments.joint_robustness DATA OUT \
        --joint-dir JOINT_RESULTS --n-jobs 12

The full experiment suite runs this automatically. The joint result folder
must contain joint_metadata.json, joint_split.csv and joint_heldout_recordings.csv.
The held-out participant and recording inventory is taken from that run;
extra recordings are not silently added. This checks identifiers, not
signal bytes or dataset integrity. Use the same dataset. No hyperparameter
selection or retuning is performed on held-out participants.

Both stencils use fixed 0.293 mm, quantile 0.977 and their respective MAD
multipliers (three-point 8; five-point selected by joint development
calibration). If no feasible five-point multiplier exists, omit its MAD
candidate only. The numerical fixed cutoff and adaptive fallback are
unchanged, not separately calibrated for five points.

### Sampling-rate robustness

Anti-alias each uninterrupted valid run separately with polyphase
resampling at 50, 75, 100, 125 and 150 Hz when below 99% of the native
rate. Use the actual rational approximation to the rate for timestamps
and dt-squared scaling. Discard too-short segments. Inject a +1 mm,
50 ms step and a +0.25 mm, 2 s raised-cosine-squared pulse after resampling,
at segment centers; pulse requires sufficient segment length. Evaluate
fixed, dt-squared, quantile and MAD at both stencil sizes. Pool finite
scores across segments of each recording-eye for adaptive calibration
rather than estimating a separate threshold per short segment. Recompute
thresholds for the step- and pulse-perturbed traces separately. Scores
are computed before concatenation, so neighborhoods never bridge gaps.

Report score eligibility, retention, rejection, step event detection
(with a two-sample flank), affected-sample incremental rejection,
incremental pulse loss among initially retained pulse samples, total
pulse loss, and fallback frequency. Rates can involve different
recordings; the same-rate stencil contrast is paired. This probes
post-resampling behavior, not attenuation of artifacts injected before
resampling or fixed-physical-duration stencils.

### Noise and missingness

Use the original noise levels (0, .01, .02, .05, .10 times baseline
standard deviation), random missingness (0, .01, .05, .10, .20 of baseline
valid samples) and single contiguous gaps (0, .05, .10, .20, .50 seconds).
Three replicates by default. For a replicate reuse the same Gaussian
draw across levels and the same random permutation for nested random
dropout. All methods see exactly the same corrupted trace. A block gap
is sampled from feasible valid runs; omit positive gap trials if none
is feasible rather than count unchanged data as a successful perturbation.
Report score eligibility among available samples, rejection among scored
samples, retention and missingness relative to the original valid signal.
Zero-level controls are included in each perturbation family.

### Full amplitude-duration grid

Signed impulses, steps, ramps and one-cycle oscillations, amplitudes
.05, .10, .20, .293, .40, .50, .75 and 1.00 mm, durations 25, 50, 100,
250 and 500 ms for nonimpulses. Impulses are one sample (duration_s=0
sentinel). Up to four shared sites per eye selected by the original
fixed three-point proxy-clean criterion and guard; all candidates use
the same sites and perturbations. Local score recomputation is confined
to the exact stencil footprint; adaptive thresholds are recomputed from
the entire updated score distribution, not just local affected samples.

Report incremental event detection within the artifact plus flank,
center rejection over all injected events, affected-sample rejection,
initial affected-sample retention, collateral loss among initially
retained flank samples, global incremental rejection and fallback rates.
Baseline rejections are not counted as newly detected artifacts. Flank
is approximately 100 ms (at least two samples). The full grid contains
256 signed conditions per method when sites exist.

### Inference and limits

The common baseline mask is held fixed in all three experiments, as in
the original ablation. No blink/range remasking is done after perturbing
the already accepted trace; even perturbations outside the original
range isolate the curvature stage. These are controlled sensitivity
experiments, not full pipeline robustness or labeled natural artifacts.
Adaptive thresholds are re-estimated per perturbed recording-eye with
the frozen hyperparameters; this includes threshold contamination effects.

Pool event/sample counts within participant. For noise/missingness,
pool counts within replicate then average replicate ratios. Report
available-case percentile and BCa 95% intervals, complete-case approximate
simultaneous confidence bands, and paired five-minus-three contrasts
within matching threshold policy and condition. Holm correction is
within experiment-family/metric (morphology/sign or perturbation type
for those experiments); not across all endpoints globally. See
UNCERTAINTY.md for degeneracy and missingness flags, assumptions and
interpretation. All results are retrospective and conditional on the
available HABS recordings and selected hyperparameters.

Outputs: sampling_rate_counts.csv, noise_missingness_counts.csv,
amplitude_duration_counts.csv, corresponding *_participants.csv,
robustness_intervals.csv, robustness_paired_contrasts.csv,
robustness_metadata.json, robustness_skipped.csv, robustness_report.md.
Counts are pooled recording-eye trials per participant (noise retains
replicate index). The interval table reports estimates and sample counts;
an experiment with no eligible observations is explicitly identified.
