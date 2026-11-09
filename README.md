# Starting notebooks

This folder contains notebooks and reusable Python code for exploring
the multimodal EEG dataset, inspecting BDF recordings, and developing
exploratory pupillometry and decoding analyses.

## Choose a starting point

| Goal                                                                  | Start here                                   |
|-----------------------------------------------------------------------|----------------------------------------------|
| Inspect BDF channels, annotations, signals, and EEG power             | `notebooks/bdf_exploration.ipynb`            |
| Explore pupil preprocessing, trial features, and arousal decodability | `notebooks/pupillometry_preprocessing.ipynb` |
| Replay a recorded EEG session through an online-style decoder         | `notebooks/real-time_decoding.ipynb`         |
| Explore the multimodal workflow                                       | `notebooks/multimodal_ai.ipynb`              |

The notebooks use the environment described in [Environment
setup](#environment-setup). Reusable pupillometry code is in
`pupillometry/`. The two top-level pupillometry modules remain as
compatibility entry points for existing imports and command-line use.

## Project layout

``` text
starting_notebooks/
├── pupillometry/
│   ├── __init__.py
│   ├── config.py
│   ├── io.py
│   ├── preprocessing.py
│   ├── features.py
│   ├── decoding.py
│   ├── diagnostics.py
│   ├── information.py
│   └── batch.py
├── notebooks/
│   ├── bdf_exploration.ipynb
│   ├── pupillometry_preprocessing.ipynb
│   ├── real-time_decoding.ipynb
│   └── multimodal_ai.ipynb
├── pupillometry_pipeline.py
├── pupillometry_mi.py
├── bdf_loader.py
├── environment.yml
├── requirements.txt
├── markers.csv
└── README.md
```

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

[`notebooks/bdf_exploration.ipynb`](notebooks/bdf_exploration.ipynb) is
a starting point for inspecting a recording. It reads channel metadata
and annotations, builds a DataFrame, plots a selected segment, and
estimates EEG power.

The reusable [`bdf_loader.py`](bdf_loader.py) also demonstrates how gaze
samples can be aligned using a `.record_map` sidecar.

**GSR units:** GSR is stored in microvolts (µV) in the BDF. The
`load_bdf` function in `bdf_loader.py` converts GSR values to
microsiemens (µS).

## Pupillometry preprocessing and analysis

Open
[`notebooks/pupillometry_preprocessing.ipynb`](notebooks/pupillometry_preprocessing.ipynb)
for the pupil analysis. The notebook discovers recordings in
`sample/CURATED/` or the selected `PREPROCESSED` layer, loads the eye
channels, and compares masking, short-gap interpolation, and low-pass
filtering.

The workflow includes:

- Signal-quality and data-retention summaries.
- Artificial-gap reconstruction checks.
- Trial-level pupil and geometry feature extraction.
- Arousal prediction evaluated on held-out participants, with videos
  shared with the test participant removed from the training data.
- Pupil, geometry-only, quality-only, and mean baselines.
- Exploratory mutual-information analyses for features and held-out
  predictions.

The current sample is small, so decoding and information estimates
should be interpreted as exploratory rather than confirmatory.

### Implementation modules

The reusable implementation is split by responsibility:

| Module                          | Responsibility                                            |
|---------------------------------|-----------------------------------------------------------|
| `pupillometry/config.py`        | Configuration objects and shared constants                |
| `pupillometry/io.py`            | Recording discovery and pupil-channel loading             |
| `pupillometry/preprocessing.py` | Signal cleaning and interpolation                         |
| `pupillometry/features.py`      | Trial-level feature extraction                            |
| `pupillometry/decoding.py`      | Held-out prediction and decoder evaluation                |
| `pupillometry/diagnostics.py`   | Quality summaries and reconstruction checks               |
| `pupillometry/information.py`   | Mutual-information estimation and cyclic-label surrogates |
| `pupillometry/batch.py`         | Batch orchestration and CSV output                        |

For code launched from the repository root, import from the module that
owns the functionality:

``` python
from starting_notebooks.pupillometry.config import PupilConfig, InformationConfig
from starting_notebooks.pupillometry.io import discover_recordings, load_pupil_recording
from starting_notebooks.pupillometry.preprocessing import clean_pupil
from starting_notebooks.pupillometry.features import build_trial_features
from starting_notebooks.pupillometry.decoding import evaluate_decodability
from starting_notebooks.pupillometry.diagnostics import quality_summary, reconstruction_check
from starting_notebooks.pupillometry.information import feature_information, prediction_information
from starting_notebooks.pupillometry.batch import run_batch
```

The top-level `pupillometry_pipeline.py` and `pupillometry_mi.py`
modules preserve compatibility with earlier notebook imports. New code
should prefer the package imports above.

### Interpretation and data limitations

The BDF exports do not preserve the original eye-sample timestamps or
blink labels. The pupil loader reconstructs sample times from the
recording sidecar; these reconstructed times should not be treated as
recovered original timestamps or precise drift correction.

Preprocessing thresholds are exploratory settings, not validated
thresholds for the recording hardware or this dataset. The notebook
documents the assumptions, settings, and references used in the
analysis.

The mutual-information analysis estimates marginal dependence in bits
between continuous features and discretized rating bands, and between
held-out predictions and rating bands. Rating bands use fixed cut points
rather than quantile-fitted bins. The analysis uses common complete-case
trials across variants and reports sample-size and neighbour-count
sensitivity information.

Cyclic-label shifts provide descriptive reference distributions. They
are not calibrated hypothesis tests, do not guarantee unbiased MI
estimates, and do not remove nonstationarity or make irregularly spaced
trials independent. For prediction MI, shifted labels are compared with
fixed held-out predictions; the model is not retrained for each shift.

### Run the batch analysis without Jupyter

With the notebook environment activated, run this command from the
repository root:

``` bash
python starting_notebooks/pupillometry_pipeline.py \
  --data-dir ./sample \
  --out-dir ./out/pupillometry_batch
```

Replace `./sample` with the dataset root containing `CURATED/`. To
process the `PREPROCESSED` layer instead, add `--layer PREPROCESSED`. By
default, all matching recordings are processed.

The batch runner loads one recording at a time and retains only the
smaller trial-feature tables between recordings. It writes result tables
as CSV files and records run settings and output filenames in
`run_metadata.json`. It does not generate plots.

Useful options:

| Option                     | Effect                                                                       |
|----------------------------|------------------------------------------------------------------------------|
| `--participants P002 P004` | Process only the selected participants                                       |
| `--max-recordings 5`       | Limit a run for an initial pilot                                             |
| `--skip-decoding`          | Skip decoder training; quality, reconstruction, and feature MI can still run |
| `--skip-reconstruction`    | Skip artificial-gap reconstruction checks                                    |
| `--skip-mi`                | Skip mutual-information analyses                                             |
| `--mi-max-surrogates 20`   | Limit the number of cyclic shifts used for MI reference distributions        |
| `--continue-on-error`      | Log a failed recording and continue with the remaining recordings            |

Missing training labels still allow quality and reconstruction analyses.
By default, an error stops the batch. With `--continue-on-error`,
failures are written to `processing_errors.csv`; a run with failures
exits with status 1. Use `--help` to see all command-line options.

The same runner can be invoked as a module:

``` bash
python -m starting_notebooks.pupillometry_pipeline --help
```

The package entry point is also available:

``` bash
python -m starting_notebooks.pupillometry.batch --help
```

## Real-time-style decoding from a recording

[`notebooks/real-time_decoding.ipynb`](notebooks/real-time_decoding.ipynb)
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
it. See the [main README](../README.md) for other download options.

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
[`DATASET.md`](../DATASET.md) for dataset details.

## Reuse the BDF loader in a job

To reuse the loader in a submitted job, copy `bdf_loader.py` together
with its imports and ensure that `mne`, `numpy`, `pandas`, and
`pyedflib` are available in the job environment.

Times returned by the loader are relative to the start of the BDF. The
loader reads the full recording into memory, so long recordings can
require substantial RAM. This is exploratory analysis code, not a
validated or production-ready preprocessing pipeline.
