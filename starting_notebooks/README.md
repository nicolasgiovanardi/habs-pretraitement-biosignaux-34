# Starting notebooks

The `starting_notebooks/` folder contains examples for exploring the data and
building a decoder. All use the notebook environment described below.

Notebooks live in `notebooks/`. Pupillometry implementation modules live in
`pupillometry/`; the two top-level pupillometry files preserve existing imports
and CLI commands. Environment files and the marker lookup stay directly in
`starting_notebooks/`.

```text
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
├── pupillometry_pipeline.py
├── pupillometry_mi.py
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

## Pupillometry preprocessing and decodability

[`notebooks/pupillometry_preprocessing.ipynb`](notebooks/pupillometry_preprocessing.ipynb) is a
separate workspace for pupil diameter and pupil geometry. It discovers every
local recording in `sample/CURATED/` (or the selected `PREPROCESSED` layer),
loads only eye channels, and compares masking, short-gap interpolation, and
low-pass filtering. It reports retention and reconstruction metrics and uses
labelled video trials to evaluate arousal prediction on held-out participants,
removing shared videos from training. Geometry-only, quality-only, and mean
baselines help interpret decodability. With the current small sample, scores
are exploratory.

The mutual information section measures marginal feature/arousal-band and
held-out prediction/arousal-band dependence in bits. It includes literature
references, within-recording cyclic-label controls, common-trial matching,
sample-size audits, and neighbour-count sensitivity checks. Its estimator is
implemented in [`pupillometry/information.py`](pupillometry/information.py),
with compatibility imports in [`pupillometry_mi.py`](pupillometry_mi.py).

Use the notebook environment below and run cells in order from the repository
root, this folder, or `notebooks/`. Reusable functions live in
[`pupillometry/`](pupillometry/); existing imports from
[`pupillometry_pipeline.py`](pupillometry_pipeline.py) continue to work.
Settings, timestamp limitations, and literature references are explained in
the notebook. Tables, figures, and run metadata are saved to `out/pupillometry/`.

### Batch runs without a notebook

With the notebook environment activated, run this from the repository root:

```bash
python starting_notebooks/pupillometry_pipeline.py \
  --data-dir ./sample \
  --out-dir ./out/pupillometry_batch
```

Replace `./sample` with the dataset root containing `CURATED/` (or use
`--layer PREPROCESSED`). All matching recordings are processed by default.
The runner loads one recording at a time, retains small trial-feature tables,
and writes full quality, reconstruction, decoding, and MI results as CSVs.
`run_metadata.json` lists the files produced by the current run.

For a selected group, add `--participants P002 P004`. For an initial pilot,
add `--max-recordings 5`. To run quality and feature MI without training a
model, add `--skip-decoding`. `--skip-reconstruction` and `--skip-mi` disable
those analyses; `--mi-max-surrogates 20` limits the shifted-label reference
computation. Otherwise the analysis settings match the notebook defaults.

Missing training labels still allow quality and reconstruction analysis.
By default, a recording error stops the run. Add `--continue-on-error` to
process the other files and log failures in `processing_errors.csv`; a run
with failures returns exit status 1. Use `--help` for all options. The runner
saves tables, not plots. It also works as
`python -m starting_notebooks.pupillometry_pipeline` with the same arguments.

The package entry point is also available as
`python -m starting_notebooks.pupillometry.batch` with the same arguments.
For Python code launched from the repository root, import directly from the
module responsible for the operation:

```python
from starting_notebooks.pupillometry.config import PupilConfig, InformationConfig
from starting_notebooks.pupillometry.io import discover_recordings, load_pupil_recording
from starting_notebooks.pupillometry.preprocessing import clean_pupil
from starting_notebooks.pupillometry.features import build_trial_features
from starting_notebooks.pupillometry.decoding import evaluate_decodability
from starting_notebooks.pupillometry.diagnostics import quality_summary, reconstruction_check
from starting_notebooks.pupillometry.information import feature_information, prediction_information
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

