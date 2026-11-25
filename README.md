# HABS pupil-artifact study

**Reproduce the proposed method:** [reproduce_method.ipynb](reproduce_method.ipynb)
 is a self-contained notebook containing the full two-stage algorithm and a
 minimal BDF/CSV loader, with no project-package imports or experiment-output
 dependencies. Its constants are historical demonstration settings until the
 corrected-mask experiments determine the final operating point. Research
 experiments remain separate.

Nine fixed-threshold masking methods evaluated under **three pillars**:
artifact reduction, signal preservation, and data availability.
Study mode adds signed binocular spike and step injections across all methods,
participant-level outcomes, and the retention versus jump-coverage frontier.
The nine methods only *mask* samples; validation uses a shared linear interpolator
on artificial gaps without changing those methods.
The BDF eye-stream loader reads only the oculometry channels.

## Methods

`raw`, `mask_only`, `mask_speed_mad`, `mask_size_zscore`,
`mask_curvature`,
`mask_binocular_disagreement`, `mask_loess`, `mask_kret_filter`, and `mask_moving_average`.

The moving-average competitor is the local trend-rejection stage of Ong et al.
(2025). Its score is the absolute deviation from the trailing mean, including
the current sample. The window spans 23 samples at 120 Hz and scales with
the export sampling rate. Scoring resumes after a gap when the window refills.
The fixed mask rejects scores above 18 times the recording-eye median score
and uses the same initial blink/range mask as the other detectors.
[Original method, equations 4–6](https://doi.org/10.3390/s25154737)

The Kret-inspired implementation uses rejection stages only,
not the complete published interpolation and smoothing pipeline.

## Run

Python 3.12; `pip install -r requirements.txt`.

```bash
# Study with all nine methods and signed binocular injections
python -m src.pupillometry.experiments.study sample out/study --participant P001

# Curvature ablations and scaling (full non-pilot cohort)
python -m src.pupillometry.experiments.curvature_experiments \
  /data out/curvature-experiments --n-jobs 3

# Small sample smoke test (P001 is a calibration participant)
python -m src.pupillometry.experiments.curvature_experiments \
  sample out/curvature-pilot --include-pilot --max-recordings 1 --n-jobs 1

# Primary three-pillar evaluation, all nine methods
python -m src.pupillometry.experiments.batch sample out/batch --max-recordings 1

# Matched-retention budgets, four kinds of synthetic injections
python -m src.pupillometry.validation.run sample out/validation --pilot --n-jobs 1
python -m src.pupillometry.validation.summary out/validation

# Detailed geometry analysis and six figures per selected recording
python -m src.pupillometry.diagnostics.geometry_report sample out/geometry \
  --task artefact --max-recordings 1 --max-plots 1

# Computational efficiency, sampled real recordings and synthetic length scaling
python -m src.pupillometry.benchmarks.efficiency /data out/efficiency

# Bundled sample smoke benchmark
python -m src.pupillometry.benchmarks.efficiency sample out/efficiency-pilot --include-pilot --max-recordings 1 --sizes 1000 5000 --repeats 2

# Calibrate adaptive curvature on development participants, evaluate held-out participants
python -m src.pupillometry.experiments.adaptive_experiments /data out/adaptive --n-jobs 3

# Regression tests
python -m unittest discover -s tests -v
```

For full-cohort analyses use the mounted dataset root instead of `sample`.
Validation without `--pilot` **excludes** the four pilot participants
P001/P002/P004/P047. HABS `process.py` defaults to `RUN = "full"`; `"all"` preserves the original study, validation and geometry subset.
Each workflow can also run separately with `"batch"`, `"validation"`,
`"geometry"`, `"study"`, or `"curvature"`. The curvature experiment
is separate from RUN=all because it is computationally intensive. Jobs are
submitted manually, not by ordinary Git pushes. Set RUN="efficiency" in
process.py to run the standalone computational benchmark.

## Primary evaluation: three pillars

**1. Artifact reduction.** Residual discontinuities per minute of adjacent
finite-pair exposure, with a fixed raw-speed MAD threshold; raw jump-episode
coverage and retained speed distributions are complementary proxies. Reporting
these alongside retention prevents a method from looking good merely because
it deletes most observations.

**2. Signal preservation.** Inject identical, smooth, shared binocular
0.25-mm / 2-second pulses into baseline-valid sections and measure the
fraction of previously accepted samples **newly rejected**, center retention,
and observed pulse-amplitude/peak-time deviations. Separately, hide
100/200-ms baseline-valid spans accepted by *all ten* methods and score
**the same linear interpolator** against the observed values with RMSE, MAE
and reconstruction success fraction. These are controlled diagnostics,
not real physiological response ground truth; the nine methods do not impute.

**3. Data availability.** Originally observed retention, rejected samples,
final finite coverage, interpolated fraction (zero for mask-only methods),
non-overlapping **2-second windows with >=80% finite samples**, and longest
valid/missing runs. Fixed windows are **not video trials**.

The HABS release also includes 256 movie clips and `videos/videos.csv` joins
clip filenames to trials, but the reported eye/video synchronization problem
makes video-locked pupil amplitude, latency, trial retention and emotion
decoding unjustified until timing is independently verified. No video clock,
emotion labels or other modality enters these metrics.

`quality.csv` has recording/eye-level quality values, `synthetic_gaps.csv`
and `synthetic_pulses.csv` contain controlled experiments. The
`comparison.csv`, `participant_summary.csv`, `three_pillars.csv` and
`three_pillars.md` files report participant-balanced summaries. Synthetic
gap RMSE/MAE is **conditional on successful reconstruction**, so compare it
with the success fraction, not alone.

The curvature-focused investigation is a separate command:
curvature_experiments.py runs seven studies without changing the production
0.293-mm threshold: threshold sensitivity, anti-aliased sampling-rate robustness,
artifact amplitude/duration sensitivity, 3/5/7/9-point leave-one-out linear
neighborhood ablation at matched retention, noise/missingness robustness,
participant-level threshold generalization (70/30 split), and participant
cohort-size scaling. It writes eight CSV outputs and a Markdown report.
The 97.7th-percentile development threshold is a calibration comparator, not
an automatically adopted replacement.

See [EVALUATION.md](docs/EVALUATION.md) and
[CURVATURE_EXPERIMENTS.md](docs/CURVATURE_EXPERIMENTS.md) for precise
estimands and caveats.

## Adaptive curvature

The optional methods mask_curvature_quantile and mask_curvature_mad use
the same three-point residual and baseline mask, with per-recording-eye
thresholds. The default nine-method panel remains frozen. The separate
adaptive experiment calibrates the MAD multiplier on a development split
and evaluates a frozen choice against fixed and quantile variants on held-out
participants. See [ADAPTIVE_CURVATURE.md](docs/ADAPTIVE_CURVATURE.md).
Set RUN="adaptive" for the HABS workflow.
The historical HABS calibration (before the blink-mask correction) selected MAD multiplier 8. For validation on
new participants, use the frozen [external protocol](docs/EXTERNAL_VALIDATION.md)
with an independent cohort manifest; the previously examined HABS cohort
cannot be made externally held out by resplitting it.

```bash
python -m src.pupillometry.experiments.external_validation \
  /independent_cohort/manifest.json out/external --n-jobs 3
```

## Computational efficiency

The standalone efficiency workflow compares the original nine pipelines
and both adaptive variants (MAD multiplier 8, quantile 0.977) with randomized repeated single-process timings, participant-paired
speedups and bootstrap intervals, throughput, separate peak traced allocation
measurements, and synthetic signal-length scaling. It reports measured
results without assuming curvature is fastest. Each run writes
`performance_run.csv` and appends to `performance_tracking.csv`, including
revision, hardware and panel metadata. Pairwise CSVs report each curvature
variant versus every other method. Use `--original-only` for the previous
nine-method benchmark. Use `--tracking-csv PATH` to share a
persistent history across distinct output directories. See
[EFFICIENCY.md](docs/EFFICIENCY.md) for protocol, outputs and caveats.

## Full experiment suite

The HABS entrypoint now defaults to `RUN = "full"`. It runs every implemented
HABS experiment, using separate output folders, calibrating five-point MAD
before timing it, and computing statistical uncertainty after the experiment
CSV files are available. The old `RUN = "all"` remains the historical
study + validation + geometry workflow.

```bash
python -m src.pupillometry.experiments.full_experiments /data out/full --n-jobs 12
```

Full efficiency timing defaults to all nonpilot recordings (rather than the
standalone 40-recording default), with five repeats and memory tracing.
A failed stage is recorded and independent stages still run; dependent
stages are skipped if their prerequisites fail. The suite raises at the
end if any required stage fails. Use a new or empty output directory.
See [FULL_EXPERIMENTS.md](docs/FULL_EXPERIMENTS.md) for scope, dependency
handling, optional independent external data and resource controls.

## Joint three- and five-point curvature

Compare the two neighborhood sizes with fixed, quantile and independently
calibrated MAD thresholds. The three-point multiplier is frozen at 8;
the five-point multiplier is selected on development participants only.

```bash
python -m src.pupillometry.experiments.joint_curvature /data out/joint --n-jobs 3
```

For HABS use `RUN = "joint_curvature"` in process.py. See
[JOINT_CURVATURE.md](docs/JOINT_CURVATURE.md) for calibration, paired confidence
intervals, collateral loss, eligibility and interpretation. The fixed
five-point cutoff is a same-numerical-threshold diagnostic, not a calibrated
five-point detector. After calibration, the efficiency CLI accepts
`--five-point-mad-multiplier SELECTED_VALUE` for the 14-method panel.

## Three/five-point robustness

The full suite automatically evaluates the original amplitude-duration
grid, Gaussian noise, random missingness, contiguous gaps and resampling
for both stencils with their fixed and adaptive threshold policies.
Standalone:

```bash
python -m src.pupillometry.experiments.joint_robustness /data out/joint_robustness \
    --joint-dir out/joint --n-jobs 3
```

This reads the joint calibration and exact held-out recording inventory.
See [JOINT_ROBUSTNESS.md](docs/JOINT_ROBUSTNESS.md) for definitions and
limitations.

## Corrected blink masking (version 2)

The common blink mask now uses elapsed-time gap merging (5 ms, not 5,000
samples) and the documented finite, nonzero difference quantile. All
methods use the correction. Historical operating points and prior results
were obtained under the old mask; run the full suite again to reassess
them. See [BLINK_MASK.md](docs/BLINK_MASK.md). The independent evaluation
manifest protocol ID is now `habs-curvature-three-point-v2`.

## Synthetic blink detection benchmark

The full suite measures blink recovery against known generated intervals,
including partial blink-like dips, negative controls, mask ablations,
template matching and blink-parameter sensitivity.

```bash
python -m src.pupillometry.experiments.blink_synthetic out/blink_synthetic
```

See [BLINK_SYNTHETIC.md](docs/BLINK_SYNTHETIC.md). No real blink labels or
HABS recordings are needed. The benchmark does not select production parameters.

## Statistical uncertainty (postprocessing)

Run the participant-level bootstrap, BCa intervals, simultaneous confidence
bands, Holm correction and exploratory retention noninferiority/equivalence
tests on existing result CSVs, without rereading the raw BDF recordings:

```bash
python -m src.pupillometry.evaluation.uncertainty out/uncertainty \
    --curvature-dir out/curvature --adaptive-dir out/adaptive \
    --efficiency-dir out/efficiency
```

Supply only available result directories (also `--external-dir` for independent
cohort results). The default 0.5 percentage-point retention margin is
exploratory; see [UNCERTAINTY.md](docs/UNCERTAINTY.md) for estimands, hypothesis
families, assumptions, limitations and output CSVs.

## Outputs

| Workflow | Main outputs |
| --- | --- |
| **Batch (primary)** | `quality.csv`: nine-method discontinuity and availability metrics; `synthetic_gaps.csv`, `synthetic_pulses.csv`: preservation controls; `comparison.csv`, `participant_summary.csv`, `three_pillars.csv`, `three_pillars.md`: participant-balanced three-pillar comparison. |
| Study | Batch outputs plus `paired_injections.csv`, `injection_participants.csv`, `participant_outcomes.csv`, and `pareto.csv`/ `pareto.png`. |
| Validation | `budgets.csv`: matched 97/98/99% retention for **curvature, speed, size** under `common_triples` and `all_valid` scopes. `injections.csv`: clean/challenging contexts with spike, short step, long step, smooth dilation. `competitor_quality.csv`, `timing_audit.csv`. The summary command generates `retention_curve.csv`, `paired_differences.csv`, `injection_summary.csv` and figures. |
| Geometry | `geometry_correlations.csv`, `blocked_geometry_association.csv` (time-only vs time-plus-geometry regression with contiguous folds and 2-second purge), `gaze_maps.csv`, `method_geometry.csv`, `events_geometry.csv`, `method_overview.csv`, plus up to six diagnostic PNGs per plotted recording. |

Batch, validation, and geometry outputs are **separate experiments**:
fixed-threshold comparisons do not control sample retention, while
matched-retention validation ranks curvature, speed MAD and size z-score. Raw-speed jump
episodes are proxies, not independently labeled sensor artifacts.
Controlled synthetic injections do not establish
population-level detection accuracy.

Gaze coordinates are in pixels, eye centers in millimeters, and optical-axis
vectors are unitless. Axis angles and center positions are relative to
within-recording references, **not** calibrated physical gaze direction or
head motion. All eye timestamps are uniform estimates from BDF export
metadata, not recovered acquisition timestamps.

The repository contains two CURATED P001 example recordings; these do not
establish full-cohort results. The binary `docs/Dataset_Paper.pdf` is
included but was not accessible for text reading through the connected
GitHub interface; channel names/units were checked against the sample
record map, not attributed to unread PDF text.

## Source layout

Run the commands from the repository root. The source package is
`src.pupillometry`; no editable installation is needed. The HABS entrypoint
remains at `process.py`.

```text
process.py                         HABS workflow selection
reproduce_method.ipynb             Self-contained selected CLEAR method
src/
  pupillometry/
    config.py                      Method parameters and pipeline registry
    frozen_curvature.py            Versioned reference configuration
    data/                          BDF and record-map loading
    processing/                    Masking, curvature and comparison methods
    evaluation/                    Quality metrics, paired inference and uncertainty
    validation/                    Matched-retention and synthetic-injection validation
    experiments/                   Batch study, blink and curvature experiments,
                                   calibration, robustness and full-suite orchestration
    diagnostics/                   Eye geometry and exploratory figures
    benchmarks/                    Runtime, scaling and full-cohort aggregation
tests/                             Regression tests
docs/                              Experimental protocols
report/                            LaTeX manuscript and report plotting scripts
```

See `docs/METHOD.md`, `docs/VALIDATION_AUDIT.md`,
`docs/PUPIL_GEOMETRY.md`, and `DATASET.md` for definitions and caveats.
Legacy batch-job wrappers, duplicated pupil-check scripts, reconstruction
experiments and trial-discovery abstractions are not restored.
