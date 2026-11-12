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
│   ├── diagnostics.py
│   ├── information.py
│   ├── batch_processing.py
│   ├── batch_reporting.py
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

## Pupillometry preprocessing metrics

Open [the pupillometry notebook](notebooks/pupillometry_preprocessing.ipynb)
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

