# HABS pupil-artifact study

Nine fixed-threshold masking methods, with three separate research workflows.
No interpolation or model training is used in the method comparison.
The BDF eye-stream loader reads only the oculometry channels.

## Methods

`raw`, `mask_only`, `mask_speed_mad`, `mask_size_zscore`,
`mask_curvature`, `mask_binocular_innovation`,
`mask_binocular_disagreement`, `mask_loess`, and `mask_kret_filter`.

The binocular differential-innovation rule is an exploratory proposed
method. The Kret-inspired implementation uses rejection stages only,
not the complete published interpolation and smoothing pipeline.

## Run

Python 3.12; `pip install -r requirements.txt`.

```bash
# Descriptive quality comparison, all nine methods
python -m starting_notebooks.pupillometry.batch sample out/batch --max-recordings 1

# Matched-retention budgets, four kinds of synthetic injections,
# binocular negative controls, and blinded review candidates
python -m starting_notebooks.pupillometry.validation.run sample out/validation --pilot --n-jobs 1
python -m starting_notebooks.pupillometry.validation.summary out/validation
python -m starting_notebooks.pupillometry.validation.ratings out/validation
# After independently completed review sheets are returned:
# python -m starting_notebooks.pupillometry.validation.ratings out/validation --ratings A.csv B.csv

# Detailed geometry analysis and six figures per selected recording
python -m starting_notebooks.pupillometry.geometry_report sample out/geometry \
  --task artefact --max-recordings 1 --max-plots 1

# Regression tests
python -m unittest discover -s tests -v
```

For full-cohort analyses use the mounted dataset root instead of `sample`.
Validation without `--pilot` **excludes** the four pilot participants
P001/P002/P004/P047. HABS `process.py` selects `RUN = "batch"`,
`"validation"`, or `"geometry"`. Jobs are submitted manually, not by
ordinary Git pushes.

## Outputs

| Workflow | Main outputs |
| --- | --- |
| Batch | `quality.csv`: nine-method per-recording/per-eye retention, observed missingness, raw jump coverage, residual speed and discontinuity rates. `comparison.csv`, `participant_summary.csv`, `analysis.md`: paired, participant-balanced summaries. |
| Validation | `budgets.csv`: matched 97/98/99% retention for **curvature, speed, size** under `common_triples` and `all_valid` scopes. `injections.csv`: clean/challenging contexts with spike, short step, long step, smooth dilation. `binocular_probes.csv`, `competitor_quality.csv`, `timing_audit.csv`, blind-review key/traces. The summary command generates `retention_curve.csv`, `paired_differences.csv`, `injection_summary.csv` and figures. The review command creates two independent reviewer packets; ratings must be supplied by people. |
| Geometry | `geometry_correlations.csv`, `blocked_geometry_association.csv` (time-only vs time-plus-geometry regression with contiguous folds and 2-second purge), `gaze_maps.csv`, `method_geometry.csv`, `events_geometry.csv`, `method_overview.csv`, plus up to six diagnostic PNGs per plotted recording. |

Batch, validation, and geometry outputs are **separate experiments**:
fixed-threshold comparisons do not control sample retention, while
matched-retention ranks only three single-eye methods. Raw-speed jump
episodes are proxies, not independently labeled sensor artifacts.
Synthetic injections and agreeing reviewers also do not establish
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

## Lean source layout

```text
process.py                              HABS mode selection
starting_notebooks/pupillometry/
  data/loader.py                        BDF + sidecar reader
  config.py                             Method parameters
  processing/                           Nine masks and numerical functions
  evaluation/artefact_reduction.py      Detailed diagnostic metrics
  batch.py, analysis.py                 Fixed-threshold comparison
  validation/{run,budgets,injections,review,ratings,summary}.py
  validation/binocular_probe.py         Independent study protocols
  geometry.py, geometry_plots.py, geometry_report.py
                                        Spatial diagnostics and figures
tests/                                  Synthetic regression tests
```

See `docs/METHOD.md`, `docs/VALIDATION_AUDIT.md`,
`docs/PUPIL_GEOMETRY.md`, and `DATASET.md` for definitions and caveats.
Legacy batch-job wrappers, duplicated pupil-check scripts, reconstruction
experiments and trial-discovery abstractions are not restored.
