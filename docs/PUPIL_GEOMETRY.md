# Geometry-aware analysis of the HABS pupil measurements

The source dataset is multimodal and the pupil stream contains substantially
more information than two diameters. The `CURATED` P001 artifact-task record
map explicitly lists 16 eye-tracking channels:

- `gaze_x`, `gaze_y` in pixels (shared gaze position);
- `pupildiameter_left` and `pupildiameter_right` in millimeters;
- `eyeballcenter{x,y,z}_left/right` in millimeters;
- `opticalaxis{x,y,z}_left/right` in unitless coordinates.

The P001 artifact sidecar reports **166.35765 Hz effective**, not the
nominal acquisition rate of 200 Hz. Sampling and segment timing must use
the individual recording's record map. The loader estimates sample times
uniformly from the export; hardware timestamps are not recovered.

The repository's `DATASET.md` documents the three tasks, canonical full
session event onsets, and per-segment `metadata_time_origin_s`.
For artifact instructions we plot at
`t_event,segment = event.onset_s - metadata_time_origin_s`.
Markers/instructions provide **task context, not annotated artifact truth**.

The checked-in `docs/Dataset_Paper.pdf` is a binary reference; the
connected GitHub text reader did not expose its contents during this
implementation. No claims here are attributed to unverified PDF passages.
The schema and timing claims are grounded in the actual record map and
`DATASET.md`.

## Command

From the repository root, with the pinned dependencies installed:

```bash
python -m starting_notebooks.pupillometry.geometry_report \
  sample out/geometry --task artefact --max-recordings 1 --max-plots 1
```

For another cohort, supply the root containing `CURATED/` and use
`--task emotion-video` or `--task all`, with a larger
`--max-recordings` if desired. `--participant P001` can be repeated
to constrain the cohort. The command reads **only eye channels** and
sidecar annotations, avoiding full-rate EEG loading.

The HABS entry point supports `RUN = "geometry"`, using artifact-task
`CURATED` recordings with a four-recording limit by default. HABS
workflows are manually dispatched. The `RUN = "batch"` mode now writes a focused recording inventory and
per-eye method-quality table; trial/reconstruction reports were intentionally
removed as unrelated to artifact-mask comparison.

## Generated figures

Per selected recording (within `figures/<recording>/`):

| File | Interpretation |
| --- | --- |
| `01_raw_geometry_timeline.png` | Both raw pupil diameters, interocular difference, gaze x/y, relative optical-axis deflection; shaded metadata windows |
| `02_gaze_pupil_maps.png` | 16x16 gaze-bin median pupil deviation and baseline-retained fraction; missing or low-count bins blank |
| `03_geometry_dependence.png` | Pupil deviation vs optical-axis deflection and eye-center displacement, and absolute interocular difference vs gaze eccentricity |
| `04_mask_comparison.png` | Raw diameter and mask raster for all nine methods, each eye separately; red means an originally observed sample was rejected |
| `05_instruction_windows.png` | Artifact-task instruction-aligned pupil, gaze and axis traces; no assertions of exact sensor artifact onset |
| `06_mask_vs_gaze.png` | Method rejection percentages among observed samples across gaze-eccentricity quantiles |

Time-series plots are display-decimated to avoid enormous raster files;
CSV statistics use full observations except for the explicitly capped
out-of-sample regression diagnostic.

## Generated CSV outputs

- `geometry_correlations.csv`: Spearman correlations between retained
  pupil diameter and gaze position, pixel eccentricity, optical-axis
  deflection and eye-center displacement. Autocorrelation invalidates
  naive independent-sample significance tests, so only descriptive rho
  and paired sample counts are reported.
- `blocked_geometry_association.csv`: five contiguous, time-blocked
  held-out folds with a **two-second training purge** around each test
  interval. Compares a quadratic time baseline against time plus gaze
  x/y, quadratic gaze terms, optical-axis deflection, and center
  displacement, on exactly the same complete-case rows.
  Both Ridge models use training-only standardization, and at most 12,000
  evenly distributed eligible samples are used per eye for this analysis.
- `gaze_maps.csv`: 16x16 gaze positions between the 1st and 99th
  percentiles of measured gaze x/y. A median pupil value is provided
  only when the bin has at least 30 baseline-retained observations.
  The denominator of the retained fraction is **all samples with
  finite gaze** in the bin, not just retained pupils.
- `method_geometry.csv`: rejection fractions for each method, eye
  and gaze-eccentricity quantile. The denominator is originally
  observed pupil samples in the bin. The `raw` pipeline rejects zero
  originally observed samples.
- `method_overview.csv`: per-recording retained and rejected fractions
  of the originally finite pupil samples, for all nine methods.
- `events_geometry.csv`: median retained pupil, relative optical-axis
  deflection, gaze position and binocular disagreement within each
  instruction-marked segment.
- `recording_timebases.csv`, `errors.csv`, `report_manifest.json`:
  provenance, timebase estimates, errors and protocol metadata.

## Mathematical interpretation

For normalized optical axes `u_e(t)`, let
`u_e,ref = normalize(median_t u_e(t))`, with the median taken componentwise.
The plotted angle is

```text
theta_e(t) = (180/pi)*arccos(clip(u_e(t) dot u_e,ref, -1, 1)).
```

This measures deviation from a **within-recording reference direction**.
It is **not** a physical gaze angle to the display, because the camera
coordinate transform and calibration are not recovered.

For center positions `c_e(t)`, the plotted quantity is

```text
delta_c_e(t) = || c_e(t) - median_t c_e(t) ||_2.
```

It is a relative tracking/position diagnostic, **not** a measurement of
true interpupillary distance or physical head translation.

Let `M_0` denote pooled squared prediction error on held-out time blocks
for the quadratic-time-only model and `M_1` the same for the extended
geometry model, evaluated on the **same observations**. The reported
association diagnostic is `100*(M_0-M_1)/M_0` percent. It may be negative.
A positive value shows additional **out-of-block predictive association**,
not a causal effect of gaze on measured pupil size or the presence of a
physiological artifact.

The visualizations can expose systematic spatial measurement effects and
data loss. They cannot on their own separate foreshortening from pupil
light reflex, video content, vergence, ocular physiology or camera tracking
artifacts. Synthetic examples and individual P001 recordings cannot
establish performance across 350+ participants.

## Privacy and data retention

BDF recordings are loaded from the user's local/HABS dataset; figures and
aggregate CSVs are written to a user-specified output directory and are not
checked into Git. Do not publicly distribute participant traces or their
derivatives without permission under the dataset agreement.
