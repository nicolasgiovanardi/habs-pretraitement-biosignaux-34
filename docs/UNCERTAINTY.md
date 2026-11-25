# Participant-level uncertainty and retention tests

This is a standalone postprocessing workflow for saved CSVs. Existing
experiment results do not need to be recomputed from BDF files. It does not
change any detector or threshold.

    python -m src.evaluation.uncertainty out/uncertainty \
        --curvature-dir out/curvature \
        --adaptive-dir out/adaptive \
        --efficiency-dir out/efficiency

Supply only available input directories. They must contain the
original detailed CSVs, not just Markdown reports or summary CSVs.
Default seed=42, repeats=4000; --repeats and --margin-pp are configurable.
Efficiency requires runtime_participant_speedups.csv (a real-recording run).
All outputs refer to the supplied panel, not a new or independent cohort.

## Estimands and weighting

Participant is the resampling unit. For threshold sensitivity, injections,
sampling and noise/missingness, pool valid event/sample/exposure numerators
and denominators within participant, then average participant ratios equally.
For neighborhood ablation, legacy CSVs lack some numerator/denominator
pairs, so use equal recording-eye weighting within participant after
matching finite results across all four stencils at each retention target.
This is explicitly not necessarily the estimand in earlier pooled reports.
For noise/missingness, pool within participant and replicate, then average
available replicate rates; the zero Gaussian-noise condition supplies the
unperturbed reference for all three perturbation families. For injections,
an impulse has duration_s=0 as a one-sample sentinel, not a physical zero
duration; keep morphology and sign separate. Sampling-rate rates are
weighted using their recorded denominators (numerators reconstructed from
the rates). Between rates, the eligible recordings can differ; simultaneous
bands restrict to common participants, not necessarily common recording-eyes.
The paired sampling contrast is scaled vs fixed within the same rate.

For adaptive evaluation, use the participant CSVs as produced
by the corresponding runner. For efficiency use log participant speedups,
then exponentiate estimates and intervals. Each available curvature variant
is a separate reference family; ratios are recomputed on paired participants. For retrospective threshold generalization, use the
already computed participant metrics, including the development-derived
threshold conditional on its selected value. Calibration uncertainty is
not propagated. The existing cohort-size empirical subsampling ranges are
not population CIs and remain unchanged. The separate historical
matched-retention validation runner's pooled-ratio CIs are not replaced.

## Intervals and hypothesis tests

Holm adjustment uses Statsmodels and paired contrast tests use SciPy
(one-sample t tests on participant differences). The custom BCa mean
implementation is retained for the documented finite-bootstrap tail
checks, shared resampling weights and explicit undefined-interval statuses.
The simultaneous bands also retain their original complete-case protocol.

For each condition and contrast: percentile and BCa 95% bootstrap intervals
for participant means (4,000 replicates by default). The BCa acceleration
uses the closed-form jackknife influence of the mean; bias correction uses
midranks for ties. Unresolved BCa tails and insufficient samples produce
missing BCa intervals with status flags. Empirically constant samples
produce a degenerate percentile interval, explicitly flagged, not evidence
of zero population uncertainty; BCa and t tests are undefined there.

For each experiment-family and metric, form a complete-case participant
matrix, resample whole rows, and compute the 95th percentile of the maximum
absolute standardized deviation of the bootstrap means from observed means
(using observed standard errors). The resulting simultaneous bands are
approximate, not exact finite-sample guarantees. Report complete-case count
and estimate separately from available-case pointwise count and estimate.
Bands for empirically constant columns are flagged and degenerate. They
are not clipped to percentage bounds. Families: threshold sweep, injection
shape/sign, neighborhood, sampling rate, perturbation type/unit, threshold
generalization, adaptive development/held-out and efficiency.
Each metric has its own family; this is not experiment-wide simultaneous
coverage across all metrics. The paired contrasts use the same participant
row, and Holm-adjusted two-sided paired t p-values within family/metric.
References are fixed 0.293 mm for threshold, 3 points within retention
target for neighborhood, fixed threshold within rate for sampling, level
zero for noise/missingness, fixed for adaptive/generalization and
each curvature reference for its own efficiency family. Injection conditions have bands but no
arbitrary pairwise hypothesis tests. Development-grid inference is
descriptive: adjusted p-values are suppressed after selection.

Paired t tests are approximations requiring independent participant units
and regular sampling distributions (normality gives exact classical t
inference); bootstrap CIs do not make these tests distribution-free.
Holm controls family-wise error when the constituent p-values are valid.
No hypothesis tests are performed for missing/constant contrasts. Missing
tests count as p=1 for the Holm family size, with their output left undefined.

## Retention noninferiority and equivalence

Let d_p = retention(candidate,p) - retention(fixed,p), in percentage
points. The default delta=0.5 pp is an exploratory project decision, not a
physiological or clinically validated margin. For independent future data
freeze a justified margin before viewing the outcomes.

- NI: H0: E[d] <= -delta vs H1: E[d] > -delta, one-sided paired t test.
- TOST: H0: E[d] <= -delta or E[d] >= delta; max of the two one-sided p-values.
  The unadjusted 90% t CI is reported, as is the one-sided 95% lower bound.
- Joint claim: coverage improvement (>0 pp) AND retention noninferiority.
  The intersection-union p-value is max(p_coverage,p_NI) computed on the
  same participants with both endpoints available.

Apply Holm across candidate variants separately for each NI, TOST and
joint-claim family. Decisions use adjusted p < 0.05, not the unadjusted
90% interval. Results for HABS are retrospective/exploratory even when
hypothesis tests pass; no multiple-comparison correction can reverse prior
cohort exposure. Coverage is a suspicious-jump proxy, not natural ground
truth. No equivalence claim follows merely from nonsignificant differences.

## Outputs

- uncertainty_pointwise_and_bands.csv: condition-level estimates, percentile,
  BCa and simultaneous intervals, sample counts and status flags.
- uncertainty_paired_contrasts.csv: paired effects, three interval types,
  raw and Holm-adjusted p-values.
- retention_hypothesis_tests.csv: NI, TOST and joint claim with raw and
  adjusted p-values, decisions, margin and participant counts.
- uncertainty_metadata.json: parameters, interpretation and source paths.

No new raw data, labels or external validation is implied.
