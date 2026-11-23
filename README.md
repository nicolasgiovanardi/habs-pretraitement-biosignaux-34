# HABS biosignal preprocessing

Pupil-diameter artifact masking and validation for HABS multimodal BDF recordings.
The active implementation is under `starting_notebooks/pupillometry/`. HABS calls
`process(data_dir, out_dir)` in [`process.py`](process.py).

## Execution modes

Set the `RUN` constant in `process.py`:

| Mode | Purpose | Data layer |
| --- | --- | --- |
| `batch` (default) | Compare nine masking methods, report trial/recording quality and synthetic-gap reconstruction | `CURATED` |
| `validation` | Matched-retention rankings, synthetic perturbations, timebase audit, blinded-review packet creation | `CURATED` |
| `geometry` | Gaze/optical-axis/eyeball-center analysis with pupil figures, event windows and method-rejection maps (first four artifact recordings by default) | `CURATED` |
| `pupil_checks` | Separate, older gaze-angle / binocular agreement study, not part of the current curvature comparison | `PREPROCESSED` |

Unknown modes raise `ValueError`. The optional legacy mode is documented in
[`pupil_checks/README.md`](pupil_checks/README.md); neither `batch` nor
`validation` imports that package.

HABS runs are manually dispatched from [GitHub Actions](.github/workflows/submit.yml).
A commit or push alone does not submit an HABS job.

## Install and run locally

Use Python 3.12 from the repository root and install
[`requirements.txt`](requirements.txt). The checked-in `sample/` contains
a small P001 subset, not the complete validation cohort.

```bash
python -m pip install -r requirements.txt

# Compare masking methods on the available CURATED sample:
python -m starting_notebooks.pupillometry.batch \
  --data-dir sample --out-dir out/batch --continue-on-error --n-jobs 1

# Pilot validation using available sample recordings:
python -m starting_notebooks.pupillometry.validation.run \
  sample out/pilot --pilot --n-jobs 1
python -m starting_notebooks.pupillometry.validation.summary out/pilot
python -m starting_notebooks.pupillometry.validation.ratings out/pilot

# Visualize and analyze the artifact-task eye geometry in the P001 sample:
python -m starting_notebooks.pupillometry.geometry_report \
  sample out/geometry --task artefact --max-recordings 1 --max-plots 1

# Synthetic regression tests:
python -m unittest discover -s tests -v
```

The batch CLI returns a nonzero exit status when recordings without eye streams
are skipped, even with `--continue-on-error`; consult `processing_errors.csv`.
For held-out validation, supply the **full** dataset root to the validation runner
and omit `--pilot`. A P001-only sample has no held-out participants.

## Pupil geometry diagnostics

The new `geometry_report` produces six visual diagnostics per plotted
recording: the bilateral pupil/gaze/axis timeline, gaze-conditioned pupil maps,
orientation and eye-center associations, a nine-method rejection raster,
artifact-instruction windows and gaze-eccentricity-dependent rejection curves.
It also writes per-recording descriptive correlations, five-block purged
out-of-sample association statistics, event tables, method summaries and
timebase diagnostics. Output is local and not committed to Git.

The gaze coordinates are in **pixels**; optical-axis deflection is relative to
each recording's median optical axis, and eyeball-center displacement is
relative to each eye's own median center. These are not calibrated physical
gaze angles or true interpupillary distance. Gaze/pupil correlations can reflect
stimulus luminance, selection through missing data, and other confounding;
they do not prove foreshortening. See
[`docs/PUPIL_GEOMETRY.md`](docs/PUPIL_GEOMETRY.md) for precise definitions.

## Preprocessing methods

All methods use the same initial invalid-value/blink mask; the extra rejection
methods act per eye and preserve values of samples they retain.

| Method | Definition |
| --- | --- |
| `raw` | Original observations (flags reported separately) |
| `mask_only` | Nonfinite/out-of-range values, detected blinks and margins |
| `mask_speed_mad` | Extra rejection when maximum neighboring dilation speed exceeds median + 16 unscaled MADs |
| `mask_size_zscore` | Extra rejection at >2.5 SD from mean when SD exceeds 10% of the mean |
| `mask_curvature` | Extra rejection for time-weighted neighbor-interpolation residual >0.293 mm |
| `mask_binocular_innovation` | Reject isolated, strongly asymmetric interocular innovations after common-mode cancellation; per-recording robust scale |
| `mask_binocular_disagreement` | Reject large departures from the local median of left-minus-right diameter, using the same eye-attribution heuristic |
| `mask_loess` | Reject unusually large deviations from robust, locally weighted linear regression, per eye |
| `mask_kret_filter` | Speed outliers, padding around gaps, two-pass trend deviations and isolated-sample filtering, per eye |

The curvature residual is

```text
r_i = |x_i - (x_(i-1) + (t_i - t_(i-1)) / (t_(i+1) - t_(i-1)) *
                    (x_(i+1) - x_(i-1)))|
```

and is defined only when the center and both neighbors are valid.
The fixed threshold was selected on nine recordings from P001, P002, P004 and P047.
These four participant IDs are excluded from subsequent held-out comparisons.

## Validation and outputs

`batch` writes `recordings.csv`, `quality_by_recording_eye.csv`,
`quality_by_trial_eye.csv`, `reconstruction_errors.csv`,
`processing_errors.csv`, and `run_metadata.json`.
Reconstruction MAE/RMSE evaluate hidden *observed* segments, not real-blink
ground truth.

`validation` writes `budgets.csv`, `injections.csv`, `timing_audit.csv`,
`skipped.csv`, `private_review_key.csv`, and `review_traces.json`.
The validation runner also writes `competitor_quality.csv` with all nine
methods evaluated on the same recordings using the same quality diagnostics.
These are **fixed-parameter** comparisons at potentially different sample
retentions; they are not matched-retention results. It additionally produces
`binocular_probes.csv` comparing eye-specific spikes, shared spikes and
shared smooth dilations between the innovation, direct-disagreement and
historical curvature rules. This is a separately reported
synthetic negative-control experiment, not a measured real-artifact benchmark.

Postprocessing writes `retention_curve.csv`, `paired_differences.csv`,
`injection_summary.csv`, reviewer ZIPs, and plots. The review-rating command
accepts two completed reviewer CSVs; no labels are fabricated by the runner.

Two matched-retention scopes must be reported **separately**:
`common_triples` (original common finite-neighborhood protocol) and
`all_valid` (all initially valid samples, with infeasible ranking budgets
excluded consistently across methods). All methods have the same retained
sample count for feasible recording-eye comparisons. Participant-cluster
bootstrap intervals quantify participant sampling variation, not reference-label
error. Injection reports separate clean and challenging contexts, short and
sustained steps, and newly versus previously rejected samples.

Pupil timestamps are uniformly estimated from BDF export and sidecars, **not**
measured per-sample acquisition timestamps. The audit exposes reconstructed
sampling-rate discrepancies; `--max-rate-discrepancy-pct` optionally fails
validation on discrepancies above an explicit tolerance. It is not an estimate
of individual timestamp error. See [`docs/VALIDATION_AUDIT.md`](docs/VALIDATION_AUDIT.md)
for the precise protocol differences, and
[`docs/BINOCULAR_METHOD.md`](docs/BINOCULAR_METHOD.md) for the new method,
its proof, prior-art audit and interpretation limits. See
[`docs/COMPETITOR_BASELINES.md`](docs/COMPETITOR_BASELINES.md) for comparator
definitions and why the Kret-inspired masking variant is not an exact
reproduction of the full published processing workflow.

## Historical results (23 November 2026; not updated by the cleanup)

The original experimental protocol is frozen at
[`ffb99bcb`](https://github.com/XuananLe/habs-pretraitement-biosignaux-34/commit/ffb99bcbafeea1e7387aa0d251ee3ca556889fd8).
For 350 participants outside the four-person calibration cohort, it reported:

| Frozen method | Suspected raw jump episodes covered | Finite observations retained |
| --- | ---: | ---: |
| Speed MAD | 12.70% | 98.88% |
| Size z-score | 21.54% | 97.92% |
| Curvature | 32.26% | 97.80% |

At matched 98% retention on the **original common-triple scope**, it reported
38.31% jump coverage for curvature, 29.82% for speed and 21.55% for size.
These are **raw-speed-defined jump coverage proxies**, not independently
annotated artifact-detection accuracy. The original independent review had
prepared windows but no completed reviewer ratings. Updated protocol results
must be computed anew from the full CURATED dataset.

## Core project files

- [`DATASET.md`](DATASET.md): source format, dataset semantics and label availability.
- [`docs/Dataset_Paper.pdf`](docs/Dataset_Paper.pdf): dataset reference.
- [`starting_notebooks/pupillometry/config.py`](starting_notebooks/pupillometry/config.py): parameters and masking methods.
- [`starting_notebooks/pupillometry/data/`](starting_notebooks/pupillometry/data): BDF loading, timestamp provenance and trial annotations.
- [`starting_notebooks/pupillometry/processing/`](starting_notebooks/pupillometry/processing): masking and interpolation operators.
- [`starting_notebooks/pupillometry/evaluation/`](starting_notebooks/pupillometry/evaluation): coverage, discontinuity and reconstruction diagnostics.
- [`starting_notebooks/pupillometry/validation/`](starting_notebooks/pupillometry/validation): held-out evaluations and reviewer materials.
- [`docs/BINOCULAR_METHOD.md`](docs/BINOCULAR_METHOD.md): mathematical proof, peer-reviewed prior art, and novelty boundary.
- [`docs/COMPETITOR_BASELINES.md`](docs/COMPETITOR_BASELINES.md): additional comparator definitions and evaluation limits.
- [`docs/PUPIL_GEOMETRY.md`](docs/PUPIL_GEOMETRY.md): geometry variables, plots, timebase assumptions and statistical limitations.
- [`tests/`](tests): synthetic regression tests.

Unmaintained exploratory scripts, generated plots and starter notebooks have
been removed from the active tree. Their history remains accessible through Git.
