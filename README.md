# HABS biosignal preprocessing

> **Validation audit:** The 23 November 2026 numerical results below describe the
> historical protocol at commit [`ffb99bcb`](https://github.com/XuananLe/habs-pretraitement-biosignaux-34/commit/ffb99bcbafeea1e7387aa0d251ee3ca556889fd8).
> The updated code adds a full-valid-sample ranking scope, synthetic stress tests,
> reconstructed-timebase audits, reviewer-consensus reporting, and regression tests.
> Results must be recomputed before assigning new numbers to the updated protocol.
> See [validation audit](docs/VALIDATION_AUDIT.md).


See the [23 November experiment log](#experiment-log-for-23-november-2026) for the pilot, full-dataset comparisons, held-out results and blinded-review status.

## HABS submission

Set `RUN = "batch"` in the root `process.py` to run the eye-only comparison on curated
recordings. It compares five methods listed below, reports recording/trial quality,
and evaluates synthetic-gap reconstruction. Outputs include recording inventory,
quality tables, reconstruction errors, processing errors, and run metadata.
`MAX_RECORDINGS = None` processes the full curated dataset; use an integer for a smoke test.

HABS requires the code on `main`. Commit and push, then open GitHub Actions,
select **HABS**, and choose **Run workflow** on `main`. A push alone does not
start a job. The results read-only credential must stay outside the repository.

This folder contains notebooks and reusable Python code for exploring
the multimodal EEG dataset, inspecting BDF recordings, and developing
exploratory pupillometry and decoding analyses.

## Choose a starting point

| Goal                                                                  | Start here                                   |
|-----------------------------------------------------------------------|----------------------------------------------|
| Inspect BDF channels, annotations, signals, and EEG power | [BDF exploration](starting_notebooks/notebooks/bdf_exploration.ipynb) |
| Compare pupil preprocessing and quality metrics | [Pupillometry](starting_notebooks/notebooks/pupillometry_preprocessing.ipynb) |
| Replay a recorded EEG session through an online-style decoder | [Real-time decoding](starting_notebooks/notebooks/real-time_decoding.ipynb) |
| Explore the multimodal workflow | [Multimodal analysis](starting_notebooks/notebooks/multimodal_ai.ipynb) |

The notebooks use the environment described in [Environment
setup](#environment-setup). Reusable pupillometry code is in
`starting_notebooks/pupillometry/`. Import directly from its implementation modules and use
`python -m starting_notebooks.pupillometry.batch` for command-line execution.

## Project layout

``` text
starting_notebooks/
├── pupillometry/
│   ├── __init__.py
│   ├── config.py
│   ├── batch.py
│   ├── decoding.py      # grouped pupil-rating cross-validation entry point
│   ├── data/           # discovery.py, loader.py, metadata.py, features.py, session.py
│   ├── processing/     # masking.py, robust.py, gaps.py, pipeline.py
│   ├── evaluation/     # four objective modules + reconstruction.py
│   └── batch_jobs/     # execution.py, reporting.py, cli.py, cross_validation.py
├── notebooks/
│   ├── bdf_exploration.ipynb
│   ├── pupillometry_preprocessing.ipynb
│   ├── real-time_decoding.ipynb
│   └── multimodal_ai.ipynb
├── bdf_loader.py
├── environment.yml
├── requirements.txt
└── markers.csv
```

`data/discovery.py` contains both `discover_recordings()` (BDF discovery)
and `recording_trials()` (pairing known start/end annotation markers).
`data/loader.py` reads eye samples; `data/metadata.py` validates their sidecars.
The shared loader for other modalities remains `starting_notebooks/bdf_loader.py`.

## Environment setup

The notebook environment is separate from the repository-root
`requirements.txt`, which is used for submitted jobs.

From the repository root, create the notebook environment with Conda:

``` bash
conda env create -f starting_notebooks/environment.yml
conda activate hackathon-eeg
```

Alternatively, create a Python 3.12 virtual environment (tested with
Python 3.12.10):

``` bash
python -m venv .venv
```

Activate `.venv` using the command appropriate for your operating
system, then install the notebook dependencies:

``` bash
python -m pip install -r starting_notebooks/requirements.txt
```

Open a notebook in your IDE and select this environment as its kernel.
Start the kernel from the repository root, `starting_notebooks/`, or
`starting_notebooks/notebooks/`, as appropriate for the notebook’s setup
cells. Run notebook cells in order.

If you prefer a browser, install Jupyter Notebook into the same
environment and start it from the repository root:

``` bash
python -m pip install notebook
jupyter notebook
```

The BDF exploration notebook’s default path points to the included
curated resting-state sample. Change the path, segment, and marker
settings to inspect other recordings. Its optional interactive viewer
opens a separate Qt window and requires a graphical desktop; the static
plots do not.

## Explore a BDF recording

[`bdf_exploration.ipynb`](starting_notebooks/notebooks/bdf_exploration.ipynb) is
a starting point for inspecting a recording. It reads channel metadata
and annotations, builds a DataFrame, plots a selected segment, and
estimates EEG power.

The reusable [`bdf_loader.py`](starting_notebooks/bdf_loader.py) also demonstrates how gaze
samples can be aligned using a `.record_map` sidecar.

**GSR units:** GSR is stored in microvolts (µV) in the BDF. The
`load_bdf` function in `bdf_loader.py` converts GSR values to
microsiemens (µS).

## Pupillometry preprocessing metrics

Open [the pupillometry notebook](starting_notebooks/notebooks/pupillometry_preprocessing.ipynb)
to compare raw measurements with artefact masking. Diagnostics include:

- Sample coverage: flagged, interpolated, and available fractions.
- Missing, rejected-observed, and interpolated sample percentages.
- Signal roughness: median and 95th-percentile absolute pupil speed in mm/s.
- Residual speed-outlier percentage using a shared raw-signal threshold.
- Residual discontinuity episodes per minute of finite-pair exposure.
- Retained observed coverage and marker-defined trial retention.

The current pipelines are:

| Pipeline | Behavior |
| --- | --- |
| `raw` | Keeps original samples and reports candidate invalid flags. |
| `mask_only` | Replaces non-finite values, out-of-range diameters (default 1–9 mm), detected blinks, and their default 20 ms margins with missing values. |
| `mask_speed_mad` | Adds a per-eye maximum-neighbour speed filter after the baseline mask. Reject speeds above median + 16 unscaled MADs, using adjacent finite samples. Adapted from [Kret & Sjak-Shie, Eqs. 1–3](https://doi.org/10.3758/s13428-018-1075-y). |
| `mask_size_zscore` | Adds the [PupEyes size-outlier rule](https://pupeyes.readthedocs.io/en/latest/api.html) after the baseline mask. Apply per recording and eye: reject diameters beyond 2.5 SD from the mean only when SD exceeds 10% of the mean. |
| `mask_curvature` | Adds a timestamp-weighted linear prediction from the two adjacent valid neighbours. Mask the centre sample if the absolute error exceeds 0.293 mm. |

The curvature cutoff was calibrated on nine CURATED pilot recordings (P001,
P002, P004, P047). Pooling eligible triples, the 35,293rd largest residual
matched the size rule's additional removal budget and rounded to 0.293 mm.
The cutoff stays fixed on subsequent participants. It assumes the same sampling
and measurement protocol. Exclude all four pilot IDs when reporting held-out results.

### Validate the masking methods

Set `RUN = "validation"` for the HABS validation job or run the module locally:

```bash
python -m starting_notebooks.pupillometry.validation.run sample out/validation --pilot --n-jobs 3
python -m starting_notebooks.pupillometry.validation.summary out/validation
python -m starting_notebooks.pupillometry.validation.ratings out/validation
```

Omit `--pilot` to evaluate the non-calibration IDs. The two local reporting
commands use matplotlib. The validation runner requires no video timestamps or labels.
Each validation run also writes `timing_audit.csv`; optional
`--max-rate-discrepancy-pct` enforces a chosen export-timebase consistency tolerance.
Per-sample hardware acquisition timestamps are unavailable.

- **Mask injections.** Sample at most 16 completely clean and eight partly
  preflagged-context windows per recording and eye. Inject isolated spikes,
  short (100 ms) and sustained (1 s) steps and smooth (1 s) Hann dilations.
  Each condition uses the same sites within its context and its own copy of
  the recording. Report both total and *new* rejections relative to each
  method's original mask; never pool the two contexts.
- **Matched retention.** Rank curvature, maximum-neighbour speed and absolute
  deviation from mean diameter in separate `common_triples` and `all_valid`
  scopes. Use the same random ordering to break ties within a scope. Match
  total retained counts to 97%, 98%, or 99% of finite input (nearest sample).
  Exclude a recording-eye from all methods if any method lacks enough defined
  scores to attain the budget. The size score's production SD gate and original
  fixed thresholds remain disabled in these ranking experiments. Do not pool
  scopes. Intervals use 4,000 paired participant-cluster bootstrap replicates.
- **Blinded review.** Randomly sample up to 50 different participants per
  decision group, reserving up to five places per group for participants with
  curvature retention below 95%. Choose eligible recording/eye proportional
  to its count of candidate centres, then use a uniformly sampled centre.
  Keep the key private. Give each independent reviewer only their ZIP.
  Score returned sheets with `python -m starting_notebooks.pupillometry.validation.ratings
  out/validation --ratings ratings_A.csv ratings_B.csv`. Report per-group rating
  fractions, uncertain votes, exact agreement and Cohen's kappa. Sampling is
  stratified and participant-balanced; pooled reviewer votes from this panel
  do not directly estimate population precision.

### Experiment log for 23 November 2026

The **historical** afternoon experiments asked whether a centre sample that differs sharply from its two neighbours can identify more suspicious jumps at a given data-retention level. The CURATED comparisons used only the eye timeline because HABS reported misalignment with videos and other modalities. **Jump coverage** is the percentage of raw speed-defined episodes for which masking breaks every above-threshold transition. **Observed retention** is the percentage of originally finite samples kept. All five production methods leave every retained diameter unchanged, so that metric alone cannot distinguish them.

#### Development and calibration

| Experiment | Data and procedure | Result |
| --- | --- | --- |
| Existing pipeline rerun | Ran the existing `pupil_checks` entry point at `a04eab5` on PREPROCESSED data. | 346 of 354 participant directories analysed in 261 s. This run used a different dataset layer and pipeline. [HABS run 45180078924](https://github.com/nicolasgiovanardi/habs-pretraitement-biosignaux-34/actions/runs/45180078924) |
| Local baseline checks | Ran raw, blink/range masking and the speed rule in `out/eye-objectives`, then added the size rule in `out/eye-objectives-comparison`. Of 27 CURATED recordings, nine had eye data across P001, P002, P004 and P047. | Across 45,604 raw jumps, coverage was 0.00% for raw, 0.01% for blink/range masking, 12.45% for speed and 16.94% for size. The [recording-level table](#recording-level-quality-outputs) gives retention. |
| Full baseline comparison | Ran the same four methods at `8199bf9`. Processed 1,390 of 1,408 recordings across 354 people. Eighteen recordings lacked eye data. | Across 6,189,556 jumps, coverage / observed retention was 0.00% / 100.00% for raw, 0.28% / 99.97% for blink/range masking, 12.71% / 98.88% for speed and 21.56% / 97.91% for size. [HABS run 45183092474](https://github.com/nicolasgiovanardi/habs-pretraitement-biosignaux-34/actions/runs/45183092474) |
| Curvature prototype | On the nine pilot recordings, predicted each eligible centre by time-weighted linear interpolation between its adjacent samples. Ranked centres by absolute prediction error. For each eye, masked the same number of extra samples as the comparator. | At the speed rule’s retention (98.47%), curvature covered 15.85% of jumps versus 12.45% for speed. At the size rule’s retention (97.83%), curvature covered 27.17% versus 16.94% for size. |
| Freeze a deployable cutoff | Pooled 1,624,659 eligible pilot residuals. The size rule removed 35,293 extra samples, so its pooled removal budget selected the 35,293rd largest residual, 0.29305664 mm. Froze the rounded threshold at 0.293 mm in `aba2d8d`. | At the fixed cutoff, curvature covered 28.68% of pilot jumps and retained 97.82% of original observations. Local output is in `out/curvature-standalone-pilot`. |
| Artificial-gap reconstruction | The pilot batch also hid observed segments and reconstructed them by linear interpolation. Pooled errors are weighted by scored samples. | At 50, 100 and 200 ms, respectively, MAE was 0.0475, 0.0491 and 0.0505 mm. RMSE was 0.0652, 0.0692 and 0.0696 mm. All 3,360, 6,640 and 13,400 hidden samples were scored. This tests the interpolation routine separately from the five masking methods. |

#### Frozen thresholds on new participants

The full curvature run processed 1,390 recordings. Excluding **all** recordings from the four calibration participants left 350 people, 1,378 recordings, 302,926,928 finite eye samples and 6,125,481 raw jump episodes. Percentages below pool counts across recordings. [HABS run 45185055857](https://github.com/nicolasgiovanardi/habs-pretraitement-biosignaux-34/actions/runs/45185055857)

| Frozen method | Jump episodes fully covered | Original observations retained |
| --- | ---: | ---: |
| Raw | 0.00% | 100.00% |
| Blink/range mask | 0.28% | 99.97% |
| Speed MAD | 12.70% | 98.88% |
| Size z-score | 21.54% | 97.92% |
| Curvature | 32.26% | 97.80% |

Curvature covered 10.72 percentage points more jumps than the size rule and retained 0.12 percentage points fewer observations. It covered more jumps than size in 231 of 350 participants and more than speed in 326. Retention fell below 95% for 17 participants with curvature, 14 with size and zero with speed.

#### Equal retention, synthetic perturbations and blinded review

**Pilot check.** We exercised the validation code on the nine pilot recordings before evaluating held-out participants. At 97%, 98% and 99% retention, respectively, curvature covered 43.83%, 27.82% and 12.25% of raw jumps. Speed covered 32.62%, 20.23% and 9.14%, and size covered 27.49%, 19.45% and 10.24%. Across 333 sites per injection type, curvature detected 332 spikes, preserved all smooth peaks and touched 61.56% of steps while masking 6.12% of affected step samples. We generated 16 pilot review windows and checked the scoring code with mock ratings.

**Held-out comparison.** We ran the frozen validation protocol at `c36b9b6`. Matching the number of samples removed per eye tests whether curvature’s coverage advantage persists when methods have the same retention. The 97% and 98% comparisons included 2,750 recording-eye pairs. The 99% comparison included 2,749. All three included 350 participants. [HABS run 45199429171](https://github.com/nicolasgiovanardi/habs-pretraitement-biosignaux-34/actions/runs/45199429171)

| Observed samples retained | Curvature jump coverage | Speed jump coverage | Size jump coverage |
| ---: | ---: | ---: | ---: |
| 97% | 54.57% | 46.25% | 28.73% |
| 98% | 38.31% | 29.82% | 21.55% |
| 99% | 18.23% | 13.60% | 12.40% |

At 98% retention, the paired curvature advantage was **8.50 percentage points over speed** (95% participant-bootstrap interval 8.05–8.93) and **16.76 points over size** (15.39–18.17).

**Held-out injections.** Each perturbation was applied separately at the same 52,468 eligible sites from 349 participants. These tests used the frozen production thresholds. Flank loss measures collateral rejection in the 100 ms on either side of an injected spike.

| Method | Spike centres masked ↑ | Smooth dilation peaks lost ↓ | Steps with any rejection ↑ | Corrupted step samples masked ↑ | Spike flank samples lost ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Blink/range mask | 0.07% | 0.00% | 0.14% | 0.11% | 0.02% |
| Speed MAD | 61.23% | 0.37% | 62.39% | 6.51% | 3.22% |
| Size z-score | 10.44% | 11.28% | 13.63% | 10.56% | 0.02% |
| Curvature | 99.94% | 0.00% | 67.04% | 6.65% | 3.28% |

Curvature performed best on isolated spikes and preserved all injected smooth peaks. Sustained offsets remain a weakness. Curvature often caught a step edge while leaving most of the affected samples intact. Size removed the largest fraction of corrupted step samples and also rejected the most smooth peaks.

**Independent review is pending.** We prepared 200 blinded windows from 149 held-out participants, 50 each where curvature and size both rejected, neither rejected, or only one rejected. The two reviewer packs contain the same traces in different orders. Independent ratings are still needed to estimate agreement and assess which real disturbances each method removed. No neural or ellipse-geometry model was trained or scored in these runs.

**Reproduction and outputs.** The [validation commands and sampling rules](#validate-the-masking-methods) reproduce the pilot with `--pilot` and the held-out analysis with that flag omitted on the full data. The HABS job IDs, in run order, were `20261123T130454-abfe2c`, `20261123T132254-89ce10`, `20261123T133426-11578b` and `20261123T145620-1b56f8`. The local summaries for the last three are under `out/<job-id>/` in `comparison_summary.csv`, `held_out_summary.csv`, and the validation files `retention_curve.csv`, `paired_differences.csv` and `injection_summary.csv`, respectively. The default HABS entry point was restored to `batch` after validation.

### Recording-level quality outputs

All five process each eye separately and leave gaps unfilled. In
`quality_by_recording_eye.csv`, compare `jump_episode_coverage_pct` (every
above-threshold transition in a raw episode must lose at least one endpoint),
`observed_retention_pct` (denominator: finite inputs), and `unchanged_retained_pct`
(exact equality on retained observations). Undefined percentages have empty cells.
All three measures use the eye timeline independently of task markers.

Local CURATED pilot (9 recordings, 4 participants, 18 recording-eye pairs;
18 other recordings had no eye stream). Percentages pool 45,604 raw jump
episodes and 1,624,706 originally finite eye samples across recordings:

| Method | Jump episodes fully covered | Original observations retained | Retained values unchanged |
| --- | ---: | ---: | ---: |
| raw | 0.000% | 100% | 100% |
| mask_only | 0.011% | 99.999% | 100% |
| mask_speed_mad | 12.448% | 98.474% | 100% |
| mask_size_zscore | 16.937% | 97.827% | 100% |

Episode coverage measures rejection of a speed-defined proxy. Rapid or extreme
physiological changes can also be rejected; checking the retained values alone
does not validate the removed intervals.

Linear interpolation is used only in the separate synthetic-gap evaluation.
The MAD speed threshold is diagnostic and selects eligible reconstruction
reference regions; it does not reject samples in `mask_only`.

Missing and interpolated percentages use all samples as the denominator;
`rejected_observed_pct` counts flagged, originally finite samples divided by
originally finite samples (zero for raw, which does not reject observations).
`flagged_fraction` includes pre-existing missing samples and candidate flags,
even for raw. Undefined ratios or speeds are saved as missing, not zero.

Speed uses adjacent finite samples without bridging gaps. The diagnostic
threshold is raw median speed + `speed_mad_multiplier` × raw unscaled MAD,
computed with SciPy and fixed across pipelines for each recording and eye.
The default multiplier of 6 is exploratory, not a validated cutoff. This follows
the robust-threshold approach in [Kret & Sjak-Shie (2019)](https://doi.org/10.3758/s13428-018-1075-y).
When MAD is zero the threshold equals the median. Lower speed alone does not
establish better cleaning: smoothing can also remove physiological changes.

The workflow uses continuous eye recordings. No labels, trial feature
extraction, or model training are required. Every batch includes reconstruction scoring.
Detection F1, real-blink reconstruction error, physiological fidelity, and
gaze-correction error require independent references. Artificial-gap MAE/RMSE
are calculated against held-out observations in every batch (see below).

### Event metadata timing rule

HABS clarification from Anton (user-provided screenshot): use
`source_start_s` and `source_end_s` for event/segment boundaries.
`requested_start_s` and `requested_end_s` are internal curation attributes
and must be ignored in participant pipelines. Do not use requested boundaries
as a fallback when source boundaries are absent.

Source and metadata timestamps may have different origins. Check the supplied
origin/offset fields before aligning these boundaries with BDF samples or
annotations; do not assume source seconds are recording-relative seconds.
Current trial segmentation uses BDF annotation times paired by
`data/discovery.py::recording_trials`; reconciliation with metadata source
boundaries remains to be validated.

### Objective metrics

Each batch now reports these project-defined objective measures:

| Objective | Implemented output | Interpretation |
| --- | --- | --- |
| Artefact reduction | `residual_discontinuity_rate_per_min`, discontinuity count, evaluated pair duration, P95 absolute speed, rejected percentage | A jump episode is a contiguous run of adjacent finite-pair speeds above the recording/eye raw median + 6 MAD threshold. Rate uses finite-pair exposure in minutes. Interpret with observed coverage; gaps are never bridged. |
| Data availability | `retained_observed_coverage_pct`, `observed_retention_pct`, `final_available_coverage_pct` | Retained observed samples must be originally finite, still finite, and not interpolated; cleaned pipelines also exclude flagged samples. Coverage divides by all samples; retention divides by originally finite samples. Raw coverage includes unvalidated observed values. |
| Trial retention | `quality_by_trial_eye.csv`, `retained_trials_pct`, `evaluated_trials` in recording quality | Marker-defined blocks/trials are retained per eye when complete eye-time coverage exists and at least 80% of samples remain observed. No samples/trials are deleted. No recognized trials gives missing summary metrics. |
| Signal preservation | Existing `reconstruction_errors.csv`: RMSE, MAE, reconstructed fraction | Synthetic-gap tests use observed references that may retain noise; these do not establish preservation of true physiological responses. |

Trial boundaries come from paired start/end annotations in `markers.csv`.
Unknown markers are ignored. Recognized incomplete pairs remain in the trial
table with `marker_status=missing_start` or `missing_end`; missing boundary times
stay empty. Nonpositive intervals have `marker_status=nonpositive_duration`.
Each unexplained issue emits a warning with recording path, marker codes, and
available times. If the matching day metadata is present, `data/session.py`
checks the event's canonical onset/duration against `source_start_s` and
`source_end_s`, using metadata/source time origins for alignment. When the
expected event end exceeds the actual exported segment, its status is
`truncated_by_export`, logged as an informational message. The CSV records
`expected_end_s`, `source_segment_end_s`, and `boundary_source` while leaving
the missing measured `end_s` empty. Protocol duration is not a measured end
marker, so a duration alone never makes the trial complete. Requested bounds
are never substituted. Without session metadata, the original missing-marker
status remains visible. Keep `Pxxx_day-N_metadata.json` beside the BDF to
enable this classification.

An unclosed start before a new start is reported as missing its end;
no end time is invented. Valid later trials continue processing.
Incomplete trials count as not retained and are excluded from decoding;
recording-level metrics and reconstruction still run. Unexpected errors raise
with recording-path context. Trial intervals are half-open.
Missingness after interpolation cannot qualify a trial for
observed-data retention. `PupilConfig(max_trial_missing_fraction=0.2)`
controls the default protocol cutoff; it is not a universal literature threshold.
The table retains trial order and onset/end time for subsequent session-trend analysis.

Additional scoring functions are available for explicit reference inputs:

```python
from starting_notebooks.pupillometry.evaluation.signal_preservation import response_errors
from starting_notebooks.pupillometry.evaluation.signal_decodability import (
    regression_scores, classification_scores,
)

# Aligned trusted/synthetic, baseline-subtracted positive dilation responses:
response = response_errors(time_s, reference_mm, processed_mm)
# Same held-out trials and ordering; call separately for valence and arousal:
scores = regression_scores(ratings, cleaned_predictions, raw_predictions,
                           video_predictions=video_only_predictions)
emotion = classification_scores(true_emotions, predicted_emotions)
```

Response scores include amplitude error (%) and absolute peak latency error
(ms). Complete response windows are required; flat, ambiguous, or nonpositive
peaks produce an explicit undefined-peak status. Amplitude error is undefined
when the reference has no positive amplitude. Regression reports MAE, RMSE,
Spearman correlation, and `delta_mae = raw_mae - cleaned_mae` (positive means
improvement), plus the optional video-only MAE comparison. Classification uses
balanced accuracy and macro F1. scikit-learn supplies error/classification
scores and SciPy supplies Spearman correlation. Constant inputs give undefined
correlation; missing regression predictions raise rather than silently drop trials.

These scoring functions do not train models or generate reference measurements.
The separate decoding command below extracts features, joins ratings, and fits
models with participant-held-out and video-held-out cross-validation.
The preprocessing batch does not run decoding or reference-response evaluation.
Joint unseen-participant/video splits, luminance control, and gaze-dependent
variation assessment remain required work. These are project evaluation choices
motivated by the cited literature, not a claim to reproduce a published composite score.

### Evaluation status and planned objectives

The batch pipelines above compare original
measurements with artefact masking. The proposed
comparison of raw, standard cleaning, simple gaze regression, and a
calibration-based correction is not implemented yet. Neither gaze-correction
method exists. Pipeline comparisons perform no interpolation or low-pass filtering.

| Evaluation | Current status | Proposed numerical outputs |
| --- | --- | --- |
| Data availability | Recording and marker-defined trial coverage/retention implemented | Session-level trend analysis |
| Artefact reduction | No block-specific evaluation | Held-out gaze dependence during eye-movement blocks; binocular change disagreement |
| Calibration transfer | No calibration fitting or correction | Residual angle dependence when applying calibration-derived correction to videos |
| Signal preservation | Response-error scoring API and synthetic-gap tests implemented; no trusted event responses or GSR comparison yet | Measured physiological preservation and cross-modal checks |
| Decodability | Separate Ridge regression command joins trial ratings and evaluates participant-held-out and video-held-out folds | Joint unseen people/videos, emotion classification training, video-only baseline, residual eye-angle prediction |
| Gap reconstruction | MAE/RMSE and reconstructed fraction implemented | Existing artificial-gap results; references may contain noise |

Speed remains a supplementary diagnostic: low speed can reward excessive
smoothing and does not prove artefact reduction or physiological preservation.
Finite output samples can still contain artefacts and must not be equated
with independently validated physiological measurements.

The decoder aligns participant/day/start/end marker keys with video IDs and
ratings. GSR comparison remains unimplemented. Eye timestamps are estimated
from the record map, so temporal alignment must be checked before interpreting
event-locked or cross-modal results. Comparing jaw activity during videos also
requires independent annotations or an appropriate measured signal.

The planned protocol should:

- Fit correction on calibration data and evaluate on separate blocks/trials.
- Specify whether a new participant's calibration is available at test time.
- Evaluate unseen participants, unseen videos, and both unseen together as
  distinct conditions; fit preprocessing models and tuning only within the
  allowed training/calibration data.
- Compare methods on identical held-out trials and report coverage and uncertainty.
- Validate the implemented 20% missing-observed-data trial cutoff for this
  dataset. It is a configurable protocol choice, not a universal threshold;
  interpolated values never count toward retained observed coverage.
- Treat improved GSR agreement and unchanged jaw/swallow responses as hypotheses.
  Account for luminance when interpreting video-onset pupil responses.
- Test whether correction improves results, without assuming that our method wins.
  No arousal result such as `r = 0.65` has been obtained by this code.

Calibration-based angle correction is motivated by
[Hayes & Petrov (2016)](https://www.alexpetrov.com/pub/brm16/).
Removing every gaze-associated change can also remove real responses; see
[Mathôt et al. (2018)](https://pmc.ncbi.nlm.nih.gov/articles/PMC5809553/).
Consequently, zero eye-angle predictability alone is not a sufficient success criterion.

### Adding a metric or method

- Add artefact metrics to `starting_notebooks/pupillometry/evaluation/artefact_reduction.py`.
- Add response fidelity metrics to `evaluation/signal_preservation.py`, coverage
  metrics to `evaluation/data_availability.py`, and prediction scores to
  `evaluation/signal_decodability.py` (paths relative to the pupillometry package).
- Add reconstruction scores to `starting_notebooks/pupillometry/evaluation/reconstruction.py`.
- Recording discovery and annotation pairing share `data/discovery.py`.
- For a separate evaluation table, call its calculation from
  `batch_jobs/execution.py::recording_tables` and register its columns in
  `batch_jobs/reporting.py::TABLE_COLUMNS`. Update metric metadata there too.
- Implement each new cleaning algorithm in its own `processing/` module and
  call it through `clean_pupil(..., algorithm=fitted_model)`, described below.
  Reconstruction evaluates linear interpolation separately; extend
  `evaluation/reconstruction.py::evaluate_reconstruction` if appropriate.
- Keep grouped model fitting in `batch_jobs/cross_validation.py` and the public
  decoding command in `decoding.py`;
  the preprocessing batch evaluates recordings without training.
- Reuse external metric implementations where possible and add focused tests
  under `tests/`.

### References and implementation differences

- Kret, M. E., & Sjak-Shie, E. E. (2019). *Preprocessing pupil size data:
  Guidelines and code*. Behavior Research Methods, 51, 1336–1342.
  [doi:10.3758/s13428-018-1075-y](https://doi.org/10.3758/s13428-018-1075-y).
  Equations 1–3 motivate normalized speed and median + n × MAD thresholds.
- Mathôt, S., & Vilotijević, A. (2023). *Methods in cognitive pupillometry:
  Design, preprocessing, and statistical analysis*. Behavior Research Methods,
  55, 3055–3077. [doi:10.3758/s13428-022-01957-7](https://doi.org/10.3758/s13428-022-01957-7).
  See the sections on missing/invalid data and verifying/visualizing quality.
- [PupEyes API documentation](https://pupeyes.readthedocs.io/en/latest/api.html)
  (`check_missing`, `artifact_rejection`, `interpolate`; accessed 2026-11-12)
  documents missing, artefact, and interpolation percentages as QC reports.

These sources motivate diagnostic families, not an exact replication. Our speed
is per adjacent finite pair; Kret & Sjak-Shie use the maximum neighboring speed
per sample. Our outlier percentage uses evaluated pairs as its denominator.
The shared raw threshold, multiplier 6, and speed median/95th-percentile summaries
are project choices. Our rejection percentage uses originally finite samples;
it is not asserted to match PupEyes' denominator. These diagnostics are not
validated accuracy scores or a standardized composite benchmark.

Blink intervals are detected with `pymovements` 0.28.0. Non-finite and
physically implausible pupil diameters are always flagged independently before
the raw and masking variants are compared.

Settings live in `config.py`; `data/` handles loading, `processing/` handles
cleaning, `evaluation/` calculates diagnostics, and `batch_jobs/` provides
execution, reporting, and CLI options. `batch.py` remains the entry point.
Notebooks import directly from these implementation modules.
The four evaluation modules follow the objectives: `artefact_reduction.py`,
`signal_preservation.py`, `data_availability.py`, and `signal_decodability.py`.
Synthetic-gap evaluation lives in `pupillometry/evaluation/reconstruction.py`.
Each objective module cites its related papers and explains implementation
differences. Gaze-correction papers motivate future evaluation; their methods
are not implemented. Response scoring requires caller-supplied references;
the decoding command generates held-out regression predictions.

### Adding our algorithm

`processing/pipeline.py` is the common processing entry point. A custom
algorithm implements `transform(frame)` and receives the full DataFrame,
including gaze and eye geometry. Fit it separately on permitted calibration
or training data before calling:

```python
cleaned = clean_pupil(video_samples, "calibration", algorithm=fitted_model)
```

The transformer returns a DataFrame with the same index and `time_s`, both
`pupildiameter_left`/`pupildiameter_right` columns, and boolean
`left_flagged`, `right_flagged`, `left_interpolated`, `right_interpolated` masks.
The dispatcher preserves input geometry, copies its input, and recalculates
the mean pupil diameter. It never fits the supplied transformer.

The batch compares all five methods above. The separate CV command uses `raw` and `mask_only`.
Before adding a learned algorithm to automatic comparisons, wire its fitting
and transformation into the calibration/training boundary of the workflow;
adding its name to `PIPELINES` alone is insufficient and raises rather than
silently using masking. Training-subject fits belong inside CV folds.
Use of a held-out participant's own calibration block must be explicitly
part of the evaluation protocol. Our correction algorithm is not implemented yet.

### Cross-validated signal decodability

From the repository root, with the same Python environment:

```bash
python -m starting_notebooks.pupillometry.decoding \
  --data-dir ./sample \
  --out-dir ./out/decoding \
  --n-splits 5
```

The default labels file is `sample/labels_train.csv`; override with
`--labels-path`. `--layer PREPROCESSED` selects that layer. All available
CPUs are used for feature extraction; `--n-jobs 2` limits workers.
Only emotion-video recordings are loaded. Missing eye streams are reported
in `processing_errors.csv`; other failures raise.

Trials join labels on participant, day, start marker, and end marker.
Duplicate keys or missing keys for evaluated participants raise; labels from
other participants are not used. Unmatched trials and missing ratings are
recorded as exclusions. Incomplete marker pairs are also recorded as exclusions
using their marker status. Both ratings must be available. Trials require complete
eye-time coverage and at least 80% finite coverage in each eye in both pipelines;
the same eligible trials are used for every comparison. Fixed per-eye features
are mean, standard deviation, 10th/90th percentiles, and linear slope (mm/s).
Features contain no video/participant IDs, ratings, or duration.

Separate `GroupKFold` protocols hold out entire participants or entire videos.
The fold count is the smaller of the requested count and available groups;
each protocol requires at least two groups. This does not test participants
and videos unseen simultaneously. Raw and masking use identical folds.
Each training fold fits median feature imputation, standardization, and
`Ridge(alpha=1)`. The comparison baseline predicts the training-fold mean rating.
There is no hyperparameter search; future tuning requires inner grouped folds.

Outputs are `decoding_features.csv` (including exclusions),
`decoding_predictions.csv` (trial keys, fold, target, and held-out predictions),
`decoding_scores.csv` (per-fold and pooled MAE, RMSE, Spearman correlation,
delta MAE versus raw, and delta MAE versus the mean predictor),
`processing_errors.csv`, and `decoding_metadata.json` (protocol/settings/versions).
Pooled scores use all out-of-fold predictions; they are not averages of fold
scores. Positive delta MAE means improvement. No emotion-classification model,
video-only predictor, luminance correction, or uncertainty interval is fitted.
These initial results quantify predictive utility and do not establish
physiological correctness. Timeline estimation and source-boundary alignment
remain limitations described above.

### Run without a notebook

From the repository root with the notebook environment activated:

```bash
python -m starting_notebooks.pupillometry.batch \
  --data-dir ./sample \
  --out-dir ./out/pupillometry_batch \
  --continue-on-error
```

Add `--max-recordings 2 --n-jobs 2` for a smoke test. Without a recording
limit, the command processes all recordings available in the selected local
dataset layer. A HABS-style local run uses the root entry point:

```bash
habs run --data ./sample --out ./out/habs
```

Replace `./sample` with a dataset root containing `CURATED/` or
`PREPROCESSED/`, and keep each BDF beside its `.record_map`.
Pupil loading requires `EffectiveSamplingFrequency` and per-channel BDF export
provenance; missing metadata raises an error rather than guessing sample counts.
Add `--layer PREPROCESSED`, `--participants P002 P004`, or
`--max-recordings 5` to select data. Joblib processes recordings in parallel
using all available CPUs by default. Use `--n-jobs 1` to run sequentially or
another positive value to limit workers. More workers require more memory.

The batch writes five CSV files and one metadata file:

| File | Contents |
| --- | --- |
| `recordings.csv` | Recording inventory, sampling rates, and padding details |
| `quality_by_recording_eye.csv` | Per-pipeline/eye artefact and coverage metrics, including trial-retention summaries |
| `quality_by_trial_eye.csv` | Marker-defined block/trial boundaries, coverage, and retention per eye |
| `reconstruction_errors.csv` | Artificial-gap linear-interpolation MAE/RMSE, scored coverage, and status |
| `processing_errors.csv` | Explicitly skipped recordings without oculometry |
| `run_metadata.json` | Settings, seed, protocol descriptions, workers, Python and package versions |

The batch saves summary metrics rather than cleaned sample time series.
The notebook provides coverage/roughness exploration and optional plots; use
the batch command for the complete set of automatic evaluation tables.

### Artificial-gap reconstruction evaluation

Every batch automatically writes `reconstruction_errors.csv`, locally and on HABS.
For each recording and eye, the default protocol hides up to 20 nonoverlapping
gaps per duration (50, 100, 200 ms) within finite, unflagged regions whose
adjacent speeds pass the raw MAD diagnostic. Each gap retains observed brackets.
Linear interpolation is evaluated only in this synthetic-gap test; it is not
a pipeline baseline. Predictions receive the damaged signal, not the hidden values.
The output identifies this test with `method=linear_interpolation`.
Scikit-learn computes MAE and RMSE in mm on reconstructed hidden samples only.
Rows report hidden/scored sample counts, gap counts, reconstructed fraction,
and status; unfilled gaps are not silently treated as zero error.

Durations are rounded to whole samples. The actual bracketing duration is
reported and must satisfy `PupilConfig.max_gap_s` for interpolation to fill it.
The seed (CLI `--seed`, default 42) and protocol are saved in run metadata.
Python callers can customize `ReconstructionConfig` through `run_batch(reconstruction_config=...)`.
This is a project validation protocol, not a benchmark replicated from the cited
papers: held-out observations may still contain noise and do not establish true
reconstruction accuracy during real blinks. HABS jobs include reconstruction evaluation
automatically through the same `run_batch` entry point.

Use `--continue-on-error` to log and skip recordings without an eye stream.
Unexpected errors always raise. The CLI exits 1 when recordings were skipped;
a run with no processed recordings writes diagnostics and then raises, including
through the HABS entry point. Use `--help` for all options.


Direct Python imports:

```python
from starting_notebooks.pupillometry.config import PupilConfig
from starting_notebooks.pupillometry.data.discovery import discover_recordings, recording_trials
from starting_notebooks.pupillometry.data.loader import load_pupil_recording
from starting_notebooks.pupillometry.processing.pipeline import clean_pupil
from starting_notebooks.pupillometry.evaluation.artefact_reduction import quality_summary
from starting_notebooks.pupillometry.batch import run_batch
```

## Real-time-style decoding from a recording

[`real-time_decoding.ipynb`](starting_notebooks/notebooks/real-time_decoding.ipynb)
trains a subject-specific EEG classifier to distinguish video-viewing
periods from rating periods. It uses event markers to label the periods,
trains on earlier cycles, evaluates on later cycles, and replays the
held-out recording in chunks to demonstrate causal, online-style
predictions.

The notebook also examines model performance, spatial patterns, and
processing times. **This is a replay of a recorded BDF, not a live
acquisition system.**

### Download the example recording

The notebook uses the preprocessed P001 day-1 emotion-video recording.
Before running it, download the BDF and its matching `.record_map`
sidecar from the [Hugging Face
dataset](https://huggingface.co/datasets/HABSteam/multimodal-eeg-emotion).

Access is per person. Sign in to Hugging Face, accept the dataset terms,
and wait for HABS to approve your request. Once access is approved, run
these commands from the repository root:

``` bash
pip install huggingface_hub
hf auth login
hf download HABSteam/multimodal-eeg-emotion \
  --repo-type dataset \
  --local-dir ./sample \
  --include "PREPROCESSED/P001/P001_day-1_task-emotion-video_multimodal.bdf" \
            "PREPROCESSED/P001/P001_day-1_task-emotion-video_multimodal.record_map"
```

This places both files in `sample/PREPROCESSED/P001/`, where the
notebook expects them. Alternatively, change `BDF` in the notebook to
the downloaded file’s path, keeping its `.record_map` sidecar next to
it.

The notebook loads the full recording into memory and may require
substantial RAM. Its optional final cell replays one minute of data at
recording speed and can be interrupted. This is a single-subject
demonstration; the recorded signal may contain eye or muscle activity as
well as brain activity.

The dataset includes three relevant tables:

- `markers.csv`: marker-code lookup; this file is included here.
- `labels_train.csv`: trial annotations.
- `participants_train.csv`: participant information.

The latter two are part of the dataset, not this folder. Download them
with `--include "*.csv"` or read them from `/data` inside a job. See
[`DATASET.md`](DATASET.md) for dataset details.

## Reuse the BDF loader in a job

To reuse the loader in a submitted job, copy `bdf_loader.py` together
with its imports and ensure that `mne`, `numpy`, `pandas`, and
`pyedflib` are available in the job environment.

Times returned by the loader are relative to the start of the BDF. The
loader reads the full recording into memory, so long recordings can
require substantial RAM. This is exploratory analysis code, not a
validated or production-ready preprocessing pipeline.

## Pupil cleaning comparison

To run it on HABS, set `RUN = "pupil_checks"` at the top of `process.py` (default is `"batch"`), push to main, then Actions → HABS → Run workflow. Results and plots: [pupil_checks/results_run9/RESULTS.md](pupil_checks/results_run9/RESULTS.md)
