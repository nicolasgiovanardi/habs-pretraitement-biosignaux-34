# Pupillometry — HABS

Focused, training-free pupil-artifact detection and visualization on the
HABS `CURATED` BDF eye streams. The repository implements **one proposed
binocular differential-innovation detector and eight comparisons**.

## Run

Install the Python 3.12 dependencies in [requirements.txt](requirements.txt).

```bash
# Nine methods, one quality table and recording/timebase inventory
python -m starting_notebooks.pupillometry.batch \
  --data-dir sample --out-dir out/batch --n-jobs 1

# Pupil/gaze/eye-geometry figures and CSVs for the checked-in artifact sample
python -m starting_notebooks.pupillometry.geometry_report \
  sample out/geometry --task artefact --max-recordings 1 --max-plots 1

# Synthetic injection, matched-retention and binocular negative controls
python -m starting_notebooks.pupillometry.validation.run \
  sample out/pilot --pilot --n-jobs 1

# Unit tests (requires runtime dependencies)
python -m unittest discover -s tests -v
```

HABS uses [process.py](process.py) with `RUN = "batch"` (default),
`"geometry"`, or `"validation"`. Runs are submitted separately;
a Git push does not execute HABS.

The sample contains only **CURATED/P001** eye streams. For held-out
validation, supply the full dataset root and omit `--pilot`.

## What is implemented?

| Name | Purpose |
| --- | --- |
| `mask_binocular_innovation` | **Proposed method:** identify isolated interocular *signed innovation* disagreement and mask the likely corrupted eye |
| `mask_binocular_disagreement` | Local-median left/right disagreement baseline |
| `mask_curvature` | Three-point interpolation-residual threshold |
| `mask_speed_mad` | Robust pupil-speed threshold |
| `mask_size_zscore` | Diameter z-score threshold |
| `mask_loess` | Robust local-trend outlier filter |
| `mask_kret_filter` | Kret–Sjak-Shie-inspired rejection stages (not the complete published pipeline) |
| `mask_only` | Nonfinite/range/blink rejection only |
| `raw` | Unmodified measurements |

All methods retain the original sampling grid. No method trains a neural network
or claims to reconstruct a missing physiological signal. See
[the method derivation](docs/BINOCULAR_METHOD.md) and
[competitor definitions](docs/COMPETITOR_BASELINES.md).

## Results

The minimal batch writes:

- `recordings.csv`: file inventory and reconstructed timebase diagnostics.
- `quality_by_recording_eye.csv`: all nine methods on every processed eye.
- `processing_errors.csv`: recordings skipped for missing eye streams.
- `run_metadata.json`: methods, parameters and run provenance.

The held-out validation runner separately writes `budgets.csv`,
`injections.csv`, `competitor_quality.csv`, `binocular_probes.csv`,
timebase audits, and independent-review materials.
Use `python -m starting_notebooks.pupillometry.validation.summary out/pilot`
for retention/injection summaries and
`python -m starting_notebooks.pupillometry.validation.ratings out/pilot`
for reviewer packets.

The geometry workflow writes six diagnostic figures per plotted recording,
plus CSVs for gaze maps, optical-axis deflection, relative eyeball-center
movement, event-aligned summaries and held-out time-block associations.
See [geometry documentation](docs/PUPIL_GEOMETRY.md).

The original full-cohort results remain in Git history at
[`ffb99bcb`](https://github.com/XuananLe/habs-pretraitement-biosignaux-34/commit/ffb99bcbafeea1e7387aa0d251ee3ca556889fd8).
**No current performance superiority claim is established.** Raw-speed jump
coverage is a proxy, not independent artifact ground truth. Eye timestamps are
uniform reconstructions from BDF export metadata, not the acquisition clock.

## Layout

```text
process.py                        HABS entry point
starting_notebooks/pupillometry/
  config.py                       Method settings
  data/                           Minimal BDF eye-stream reader
  processing/                     Nine method implementations and dispatch
  evaluation/artefact_reduction.py Quality metrics
  batch.py                        Simple batch comparison
  geometry*.py                    Geometry analysis, plots, CLI
  validation/                     Held-out tests, injections, blind review
tests/                             Synthetic unit tests
docs/                              Mathematical methods, audits, dataset paper
sample/CURATED/P001/               Two sample recordings with sidecars
```

See [DATASET.md](DATASET.md) for the dataset schema and event time origins.
