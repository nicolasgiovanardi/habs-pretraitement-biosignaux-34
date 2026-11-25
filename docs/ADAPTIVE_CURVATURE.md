# Adaptive curvature

> **Blink-mask version 2:** All current workflows use corrected elapsed-time
> gap merging and a nonzero finite-difference quantile. Historical results
> and operating-point calibration used the earlier mask. The old fixed
> cutoff 0.293 mm, quantile 0.977 and three-point MAD multiplier 8 are retained
> as reference settings, not revalidated by this code change. See
> [BLINK_MASK.md](BLINK_MASK.md) for the exact behavior and rerun requirements.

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
in frozen_curvature.py uses that value for the efficiency and external
validation workflows. The calibration runner never overwrites production settings.

## Experiment

python -m starting_notebooks.pupillometry.adaptive_experiments DATA OUT --n-jobs 3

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

## Outputs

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
for the historical nine-method panel. A frozen external-cohort protocol is
specified in [EXTERNAL_VALIDATION.md](EXTERNAL_VALIDATION.md). Independent
cohort data and external results are not supplied by this implementation.
