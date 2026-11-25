# Joint three/five-point robustness

> **Blink-mask version 2:** All current workflows use corrected elapsed-time
> gap merging and a nonzero finite-difference quantile. Historical results
> and operating-point calibration used the earlier mask. The old fixed
> cutoff 0.293 mm, quantile 0.977 and three-point MAD multiplier 8 are retained
> as reference settings, not revalidated by this code change. See
> [BLINK_MASK.md](BLINK_MASK.md) for the exact behavior and rerun requirements.

Run the three additional robustness experiments after joint calibration:

    python -m starting_notebooks.pupillometry.joint_robustness DATA OUT \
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

## Sampling-rate robustness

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

## Noise and missingness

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

## Full amplitude-duration grid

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

## Inference and limits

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
