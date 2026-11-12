# Starting notebooks

## HABS submission

The root `process.py` runs the pupil preprocessing comparison on all curated
recordings. It writes raw/processed MI, coverage, roughness,
recording inventory, errors, and run metadata into the platform output directory.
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
| Inspect BDF channels, annotations, signals, and EEG power             | `notebooks/bdf_exploration.ipynb`            |
| Compare pupil raw/processed MI, sample coverage, and signal roughness | `notebooks/pupillometry_preprocessing.ipynb` |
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
│   ├── diagnostics.py
│   ├── information.py
│   ├── batch_processing.py
│   ├── batch_reporting.py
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

## Pupillometry preprocessing metrics

Open [the pupillometry notebook](starting_notebooks/notebooks/pupillometry_preprocessing.ipynb)
to compare raw, masking, short-gap interpolation, and interpolation plus
low-pass filtering. Only three outputs are used:

- Raw-versus-processed pupil-diameter MI in bits, at fixed bin widths.
- Sample coverage: flagged, interpolated, and available fractions.
- Signal roughness: median absolute pupil-change speed in mm/s.

The workflow uses continuous eye recordings. No labels, trial feature
extraction, model training, or reconstruction scoring are required. MI uses
common finite sample pairs per recording and eye; its shifted-sequence values
are descriptive MI references. High MI can preserve artefacts as well as useful
variation, so interpret it alongside coverage and roughness.

Blink intervals are detected with `pymovements` 0.28.0. Non-finite and
physically implausible pupil diameters are always flagged independently before
the masking, short-gap interpolation, and low-pass variants are compared.

Shared modules provide settings (`config.py`), loading (`io.py`), cleaning
(`preprocessing.py`), coverage/roughness (`diagnostics.py`), raw/processed MI
(`information.py`), and sequential batch orchestration (`batch.py`,
`batch_processing.py`, `batch_reporting.py`). Existing imports from
`pupillometry_pipeline.py` and `pupillometry_mi.py` expose these operations.

### Run without a notebook

From the repository root with the notebook environment activated:

```bash
python -m starting_notebooks.pupillometry.batch \
  --data-dir ./sample \
  --out-dir ./out/pupillometry_batch
```

Replace `./sample` with a dataset root containing `CURATED/` or
`PREPROCESSED/`, and keep each BDF beside its `.record_map`.
Add `--layer PREPROCESSED`, `--participants P002 P004`, or
`--max-recordings 5` to select data. Joblib processes recordings in parallel
using eight workers by default. Use `--n-jobs -1` for all available CPUs or
`--n-jobs 1` to run sequentially. More workers require more memory.

The outputs are `recordings.csv`, `quality_by_recording_eye.csv`,
`raw_processed_mutual_information.csv`, `processing_errors.csv`, and
`run_metadata.json`. The notebook also saves plots.

MI defaults use 0.05, 0.1, and 0.2 mm bins, sample pairs approximately every
0.2 s, and at most 5,000 pairs. Options include
`--signal-mi-bin-widths-mm 0.1`, `--signal-mi-spacing-s 0.2`,
`--signal-mi-max-pairs 5000`, and `--signal-mi-max-surrogates 19`.
Use `--continue-on-error` to log failed recordings and continue; any failures
produce exit status 1. Use `--help` for all options.

Direct Python imports:

```python
from starting_notebooks.pupillometry.config import PupilConfig, SignalInformationConfig
from starting_notebooks.pupillometry.io import load_pupil_recording
from starting_notebooks.pupillometry.preprocessing import clean_pupil
from starting_notebooks.pupillometry.diagnostics import quality_summary
from starting_notebooks.pupillometry.information import raw_processed_information
from starting_notebooks.pupillometry.batch import run_batch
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
