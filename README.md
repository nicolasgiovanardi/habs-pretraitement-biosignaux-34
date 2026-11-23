# Nine-method pupil-artifact comparison (HABS)

One small workflow compares **all nine original masking methods** on HABS
`CURATED` oculometry recordings, summarizes the results, and analyzes
recorded pupil geometry (gaze, eyeball centers, optical axes).

| Method | Role |
| --- | --- |
| `raw` | Original values; no rejection |
| `mask_only` | Shared range, nonfinite and blink mask |
| `mask_speed_mad` | Adjacent dilation-speed MAD outliers |
| `mask_size_zscore` | Extreme pupil diameters |
| `mask_curvature` | Three-point interpolation residual |
| `mask_binocular_innovation` | Proposed signed differential innovation |
| `mask_binocular_disagreement` | Local-median interocular difference |
| `mask_loess` | Robust local-linear trend residual |
| `mask_kret_filter` | Kret–Sjak-Shie-inspired *rejection stages* |

All methods operate on the same input, use the same baseline invalid/blink
rule, and leave retained observations unchanged. They **do not interpolate**.

## Run

Python 3.12:

```bash
pip install -r requirements.txt
python -m starting_notebooks.pupillometry.batch sample out/pilot --max-recordings 1
python -m unittest discover -s tests -v
```

The `process(data_dir, out_dir)` entry point runs the same analysis over
the full HABS `CURATED` dataset. HABS submission is manual.

## Results and analysis

The single runner produces:

- `quality.csv`: each method, recording, and eye; observed retention and
  raw-speed-defined jump episode coverage.
- `comparison.csv`: **all nine methods** with pooled and participant-mean
  retention/coverage plus paired differences versus `mask_only`.
- `participant_summary.csv`: participant-level aggregation before comparison.
- `synthetic_probes.csv`, `probe_summary.csv`: unilateral versus shared spike
  controls for curvature and the two binocular methods.
- `analysis.md`: compact, automatically generated descriptive comparison.
- `geometry_features.csv`: per-recording, per-eye descriptive Spearman
  association of baseline-retained pupil diameter with gaze, relative
  optical-axis deflection and relative eyeball-center displacement.
- `geometry_rejection.csv`, `geometry_comparison.csv`: nine-method rejected
  fractions across within-recording gaze-eccentricity quartiles, with
  participant-balanced and pooled summaries.
- `geometry_gaze_map.csv`: gaze-bin pupil medians and baseline coverage.
- `geometry_correlations_summary.csv`, `geometry_analysis.md`: concise
  descriptive geometry summary and interpretation limits.
- `recordings.csv`, `skipped.csv`, `run_metadata.json`: provenance.

The methods have **different sample retention at fixed thresholds**.
Therefore this is *not* a matched-retention ranking or independent
artifact-detection accuracy benchmark. Raw jump coverage is a discontinuity
proxy, not ground truth. The P001-only sample cannot support general claims.
Actual hardware timestamps are unavailable; export timestamps are estimated.

See [METHOD.md](docs/METHOD.md) for precise assumptions and
[DATASET.md](DATASET.md) for input provenance. Historical exploratory
geometry and elaborate validation workflows remain in Git history.

## Code layout

```text
process.py
starting_notebooks/pupillometry/
  batch.py                      Run all nine methods and analyze
  analysis.py                   Participant-balanced comparison
  config.py                     Fixed thresholds
  data/loader.py                Read BDF eye channels
  processing/                  Nine masks and shared primitives
  evaluation/                  Retention and jump proxy
  geometry.py                   Spatial features and descriptive analysis
  validation/binocular_probe.py Synthetic binocular controls
tests/                           Algorithmic invariants
```
