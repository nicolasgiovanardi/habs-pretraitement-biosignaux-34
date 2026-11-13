# Starting notebooks

The `starting_notebooks/` folder contains examples for exploring the data and
building a decoder. All use the notebook environment described below.

Notebooks live in `notebooks/`. Pupillometry implementation modules live in
`pupillometry/`; import directly from its implementation modules and use
`python -m starting_notebooks.pupillometry.batch` from the repository root.
Environment files and the marker lookup stay directly in
`starting_notebooks/`.

```text
starting_notebooks/
├── pupillometry/
│   ├── __init__.py
│   ├── config.py
│   ├── batch.py
│   ├── reconstruction.py
│   ├── data/           # discovery.py, loader.py, metadata.py
│   ├── processing/     # masking.py, robust.py, gaps.py, filtering.py, pipeline.py
│   ├── evaluation/     # quality.py, information.py
│   └── batch_jobs/     # execution.py, reporting.py, cli.py
├── notebooks/
│   ├── bdf_exploration.ipynb
│   ├── pupillometry_preprocessing.ipynb
│   ├── real-time_decoding.ipynb
│   └── multimodal_ai.ipynb
├── bdf_loader.py
├── environment.yml
├── requirements.txt
├── markers.csv
└── README.md
```

## Exploring a BDF recording

[`notebooks/bdf_exploration.ipynb`](notebooks/bdf_exploration.ipynb)
is a starting point for inspecting a recording: it reads channel metadata and
annotations, builds a DataFrame, plots a selected segment, and estimates EEG
power. The reusable [`bdf_loader.py`](bdf_loader.py) also
illustrates how gaze samples can be aligned using a `.record_map` sidecar.

GSR is stored in microvolts (µV) in the BDF. When loading the BDF with
`load_bdf` from `bdf_loader.py`, GSR values are converted to microsiemens (µS).

## Pupillometry preprocessing metrics

Open [the pupillometry notebook](notebooks/pupillometry_preprocessing.ipynb)
to compare raw, masking, short-gap interpolation, and interpolation plus
low-pass filtering. Diagnostics include:

- Raw-versus-processed pupil-diameter MI in bits, at fixed bin widths.
- Sample coverage: flagged, interpolated, and available fractions.
- Missing, rejected-observed, and interpolated sample percentages.
- Signal roughness: median and 95th-percentile absolute pupil speed in mm/s.
- Residual speed-outlier percentage using a shared raw-signal threshold.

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
extraction, or model training are required. Every batch includes reconstruction scoring. MI uses
common finite sample pairs per recording and eye; its shifted-sequence values
are descriptive MI references. High MI can preserve artefacts as well as useful
variation, so interpret it alongside coverage and roughness.
Masking and interpolation MI can equal raw MI on this common observed subset.
Detection F1, real-blink reconstruction error, physiological fidelity, and
gaze-correction error require independent references. Artificial-gap MAE/RMSE
are calculated against held-out observations in every batch (see below).

### Evaluation status and planned objectives

The implemented pipelines are `raw`, `mask_only`, `short_linear`, and
`short_linear_lowpass`. These compare basic cleaning stages. The proposed
comparison of raw, standard cleaning, simple gaze regression, and a
calibration-based correction is not implemented yet. The low-pass pipeline is
a candidate standard-cleaning baseline; neither gaze-correction method exists.

| Evaluation | Current status | Proposed numerical outputs |
| --- | --- | --- |
| Data availability | Recording/eye missingness, rejection, interpolation, and finite-sample fractions implemented | Per-trial observed and reconstructed coverage; excluded-trial fraction; missingness trend over session |
| Artefact reduction | No block-specific evaluation | Held-out gaze dependence during eye-movement blocks; binocular change disagreement |
| Calibration transfer | No calibration fitting or correction | Residual angle dependence when applying calibration-derived correction to videos |
| Signal preservation | No event-aligned or cross-modal evaluation | Baseline-relative video-onset amplitude/latency; pupil–GSR association; changes during jaw/swallow control blocks |
| Decodability | No ratings integration or decoder | Held-out arousal correlation and prediction error; residual eye-angle prediction performance |
| Gap reconstruction | MAE/RMSE and reconstructed fraction implemented | Existing artificial-gap results; references may contain noise |

MI and speed remain supplementary diagnostics: high raw–processed MI can
preserve noise, while low speed can reward excessive smoothing. Neither proves
artefact reduction or physiological preservation. Finite output samples include
interpolated values and must not be equated with valid observed measurements.

The next prerequisite is aligning event markers, task blocks, video IDs,
ratings, and pupil/GSR signals. The loader currently reads annotations but the
evaluation does not segment trials or use GSR. Eye timestamps are estimated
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
- Define a trial missingness rule before evaluation. A 20% cutoff is a candidate
  protocol choice, not an implemented or universal threshold; keep observed
  missingness separate from missingness after interpolation.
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

- Add quality calculations to `pupillometry/evaluation/quality.py`.
- Add reconstruction scores to `pupillometry/reconstruction.py`.
- For a separate evaluation table, call its calculation from
  `batch_jobs/execution.py::recording_tables` and register its columns in
  `batch_jobs/reporting.py::TABLE_COLUMNS`. Update metric metadata there too.
- Add a cleaning method to `config.py::PIPELINES` and
  `processing/pipeline.py::clean_eye`. Reconstruction currently compares two
  explicitly named methods; extend `evaluate_reconstruction` if appropriate.
- Keep model training and held-out evaluation in a separate workflow; the
  current batch entry point evaluates continuous recordings without training.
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
it is not asserted to match PupEyes' denominator. These diagnostics and raw/processed
MI are not validated accuracy scores or a standardized composite benchmark.

Blink intervals are detected with `pymovements` 0.28.0. Non-finite and
physically implausible pupil diameters are always flagged independently before
the masking, short-gap interpolation, and low-pass variants are compared.

Settings live in `config.py`; `data/` handles loading, `processing/` handles
cleaning, `evaluation/` calculates diagnostics, and `batch_jobs/` provides
execution, reporting, and CLI options. `batch.py` remains the entry point.
Notebooks import directly from these implementation modules.

### Run without a notebook

From the repository root with the notebook environment activated:

```bash
python -m starting_notebooks.pupillometry.batch \
  --data-dir ./sample \
  --out-dir ./out/pupillometry_batch
```

Replace `./sample` with a dataset root containing `CURATED/` or
`PREPROCESSED/`, and keep each BDF beside its `.record_map`.
Pupil loading requires `EffectiveSamplingFrequency` and per-channel BDF export
provenance; missing metadata raises an error rather than guessing sample counts.
Add `--layer PREPROCESSED`, `--participants P002 P004`, or
`--max-recordings 5` to select data. Joblib processes recordings in parallel
using eight workers by default. Use `--n-jobs -1` for all available CPUs or
`--n-jobs 1` to run sequentially. More workers require more memory.

The outputs are `recordings.csv`, `quality_by_recording_eye.csv`,
`raw_processed_mutual_information.csv`, `reconstruction_errors.csv`,
`processing_errors.csv`, and
`run_metadata.json`. The notebook also saves plots.

### Artificial-gap reconstruction evaluation

Every batch automatically writes `reconstruction_errors.csv`, locally and on HABS.
For each recording and eye, the default protocol hides up to 20 nonoverlapping
gaps per duration (50, 100, 200 ms) within finite, unflagged regions whose
adjacent speeds pass the raw MAD diagnostic. Each gap retains observed brackets.
The same gaps are used for short linear interpolation and interpolation plus
low-pass filtering. Predictions receive the damaged signal, not the hidden values.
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

MI defaults use 0.05, 0.1, and 0.2 mm bins, sample pairs approximately every
0.2 s, and at most 5,000 pairs. Options include
`--signal-mi-bin-widths-mm 0.1`, `--signal-mi-spacing-s 0.2`,
`--signal-mi-max-pairs 5000`, and `--signal-mi-max-surrogates 19`.
Use `--continue-on-error` to log and skip recordings without an eye stream.
Unexpected errors always raise. The CLI exits 1 when recordings were skipped;
a run with no processed recordings writes diagnostics and then raises, including
through the HABS entry point. Use `--help` for all options.

Low-pass runs with at most nine finite samples cannot be filtered using the
configured padding: they emit a warning and are counted in
`unfiltered_finite_samples`, with `filtering_status=skipped_short_runs`.
Other statuses are `applied`, `no_finite_samples`, and `not_requested`.
MI with insufficient data for shifted controls keeps its MI estimate but reports
`status=no_surrogate_shifts` and `n_surrogates=0`.

Direct Python imports:

```python
from starting_notebooks.pupillometry.config import PupilConfig, SignalInformationConfig
from starting_notebooks.pupillometry.data.loader import load_pupil_recording
from starting_notebooks.pupillometry.processing.pipeline import clean_pupil
from starting_notebooks.pupillometry.evaluation.quality import quality_summary
from starting_notebooks.pupillometry.evaluation.information import raw_processed_information
from starting_notebooks.pupillometry.batch import run_batch
```

The notebooks have their own dependencies, separate from the repository root
`requirements.txt` used for submitted jobs. From the repository root, create an
environment using either Conda:

```bash
conda env create -f starting_notebooks/environment.yml
conda activate hackathon-eeg
```

or a Python 3.12 (tested with 3.12.10) virtual environment, activated according to your platform:

```bash
python -m venv .venv
# Activate .venv, then:
python -m pip install -r starting_notebooks/requirements.txt
```

Open the notebook in your IDE's notebook interface and select the new
environment as its kernel. Start the kernel in the repository root or
`starting_notebooks/` or `starting_notebooks/notebooks/`. Run the cells in order;
the default path points to the
included curated resting-state sample. Adjust the file path, segment and marker
settings to explore other recordings. The optional interactive viewer opens a
separate Qt window and requires a graphical desktop; the static plots work
without it.

If you prefer a browser, install Jupyter Notebook in the notebook environment
(`python -m pip install notebook`), then run `jupyter notebook` from the
repository root and open a notebook in `starting_notebooks/notebooks/`.

## Real-time decoding from a recording

[`notebooks/real-time_decoding.ipynb`](notebooks/real-time_decoding.ipynb)
trains a subject-specific EEG classifier to distinguish video viewing from
rating periods. It uses event markers to label the periods, trains on earlier
cycles and evaluates on later cycles, then replays the held-out recording in
chunks to demonstrate causal, online-style predictions. The notebook also
inspects model performance, spatial patterns and processing times. The replay
uses a recorded BDF; it is not a live acquisition system.

Use the same notebook environment and start the kernel in the repository root,
`starting_notebooks/`, or `starting_notebooks/notebooks/`. The setup cell adds
the shared module directory to the import path. Before running the
notebook, download the preprocessed P001 day-1 emotion-video BDF and its
matching `.record_map` from the [Hugging Face dataset](https://huggingface.co/datasets/HABSteam/multimodal-eeg-emotion).
Access is per person: sign in to Hugging Face, accept the dataset terms, and
wait for HABS to approve your request. Once approved, run these commands from
the repository root:

```bash
pip install huggingface_hub
hf auth login
hf download HABSteam/multimodal-eeg-emotion --repo-type dataset --local-dir ./sample --include "PREPROCESSED/P001/P001_day-1_task-emotion-video_multimodal.bdf" "PREPROCESSED/P001/P001_day-1_task-emotion-video_multimodal.record_map"
```

This places both files in `sample/PREPROCESSED/P001/`, where the notebook
expects them. Alternatively, change `BDF` in the notebook to point to the
downloaded BDF, keeping its sidecar next to it. See the [main README](../README.md)
for more download options.

The notebook loads the whole recording into memory and can require substantial
RAM. The optional final cell replays one minute at recording speed; it can be
interrupted. The result is a single-subject demonstration and may reflect eye
or muscle activity as well as brain signals.

Three tables describe the dataset: `markers.csv` (marker codes), `labels_train.csv`
(trial annotations) and `participants_train.csv` (participant information). Only `markers.csv`
is already in this repository, as it's needed for [`notebooks/real-time_decoding.ipynb`](notebooks/real-time_decoding.ipynb) — the three are part of the dataset, so take them
with `--include "*.csv"`, or read them from `/data` inside a job. See
[DATASET.md](../DATASET.md) for details.

## Using the loader in a job

To reuse the loader in a submitted job, copy the module including its imports
and check its dependencies (`mne`, `numpy`, `pandas`, and `pyedflib`) are in the
root `requirements.txt`. Times are relative to the start of the BDF. The loader
reads the whole recording into memory, so long files can require substantial
memory. This is exploratory analysis, not a finished preprocessing pipeline.

