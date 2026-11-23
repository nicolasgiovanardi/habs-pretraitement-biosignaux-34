# Pupil geometry variables and interpretation

The P001 `CURATED` artifact-task BDF `.record_map` declares an **oculometry**
stream with 16 channels. Pupil diameters are in mm; `gaze_x`, `gaze_y` in
pixels; `eyeballcenter{x,y,z}_left/right` in mm; and
`opticalaxis{x,y,z}_left/right` are unitless vectors.

The sample reports a nominal sampling frequency of 200 Hz but an **effective
frequency of 166.3576488644 Hz**. The loader reconstructs a uniform time axis
from the BDF/record-map export, not hardware timestamps. Pupil geometry is
computed on the same export samples as the nine-method mask comparison.

## Operational definitions

Let `u_e(t)` be the normalized recorded optical-axis vector and `u_ref`
the normalized componentwise median of its valid unit vectors in a recording.
The reported `axis_deflection_e_deg` is

```text
(180/pi) * arccos(clip(u_e(t) dot u_ref, -1, +1)).
```

This is *relative deflection*, **not calibrated gaze angle** to a screen.

For eye-center coordinates `c_e(t)` in millimeters, define

```text
center_displacement_e_mm = norm(c_e(t) - component_median_t(c_e(t))).
```

This is a within-recording spatial proxy, **not absolute head displacement**
or true interpupillary distance.

For finite pixel gaze coordinates, `gaze_eccentricity_px` is Euclidean
distance to the within-recording median gaze coordinate. It is **not visual
angle in degrees** or necessarily distance from screen center.

## Outputs and denominators

- `geometry_features.csv`: per-eye Spearman correlations between raw pupil
  diameter *retained by the shared `mask_only` baseline* and each geometry
  feature. Report correlations only with >=40 nonconstant complete samples.
  These are descriptive; autocorrelated samples are not independent trials.
- `geometry_gaze_map.csv`: 8x8 map over the 1st--99th percentile ranges
  of finite pixel gaze. Map-cell coverage is baseline-retained pupils divided
  by **all samples with finite gaze in the cell**. Display the pupil median
  only with >=20 retained pupil observations.
- `geometry_rejection.csv`: for each of the nine methods, the percentage
  of originally observed pupil values rejected within each of four *local*
  gaze-eccentricity quartiles. Skip recordings with tied quartile boundaries.
- `geometry_comparison.csv`: participant-mean and pooled rejection fractions
  by method and local eccentricity quartile.
- `geometry_correlations_summary.csv`: per-participant median correlations,
  then median over participants, without naive p-values.

This code cannot establish that gaze changes *cause* changes in pupil diameter
or that all spatial effects are camera foreshortening: light reflex, stimulus
content, accommodation, missingness and tracker performance may confound them.
The analysis is conducted on the dataset's available BDF export channels and
does not presume image- or calibration-level recovery.

**Paper-reading status:** The repository includes `docs/Dataset_Paper.pdf`,
but its binary content was unavailable through the connected GitHub text
interface at authoring time. Channel names, units, and sampling values above
were verified against `sample/CURATED/P001/*.record_map`, **not** inferred
from unread PDF passages.
