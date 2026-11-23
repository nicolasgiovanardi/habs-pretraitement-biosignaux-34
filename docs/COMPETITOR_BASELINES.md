# Additional comparator masks (23 November 2026)

These baselines have been added to `BATCH_PIPELINES`. All operate on the same
`CURATED` recordings and initial blink/range masks as the main method. They
return rejected-sample masks and **do not fill** missing values. Their initial
parameters are explicit exploratory choices, not optimized on held-out data.

## Direct binocular disagreement (`mask_binocular_disagreement`)

For each simultaneously valid eye pair form `d_i=x_L,i-x_R,i`.
Let `m_i` be the centered, one-second rolling median of `d` using
actual sample timestamps. A candidate is

```text
|d_i - m_i - median_j(d_j-m_j)| > 6*max(0.01 mm, 1.4826*MAD(d-m)).
```

At least 40 usable reference samples are required. For fair attribution,
both this comparator and the innovation algorithm select the eye
whose signed three-sample interpolation residual exceeds the other
eye's in magnitude by at least 0.03 mm. It does not use curvature in the
*anomaly score*, though attribution still uses local temporal residuals.
Neither method identifies the true corrupted eye without extra assumptions.

## Robust local linear trend (`mask_loess`)

At every center `t_i`, estimate `beta_0,beta_1` by weighted least squares:

```text
min_{beta_0,beta_1} sum_j w_ij*(x_j-beta_0-beta_1*(t_j-t_i))^2
```

where `w_ij=(1-|t_j-t_i|^3/h^3)^3` for `|t_j-t_i|<h` and zero
elsewhere, with `h=0.25 s` (0.5-second total span). One robust
Tukey-bisquare reweighting iteration gives the trend `s_hat_i`.
Flag initially valid samples when `|x_i-s_hat_i|` exceeds
`max(0.02 mm, median(|r|)+6*MAD(|r|))`.
For a uniform export-timebase, the same local-linear regression is
computed efficiently using convolutions; for irregular timestamps,
regression weights are evaluated against actual times.

These are pointwise rejection scores, **not** a reconstruction filter.
No filled/smoothed samples are counted as retained.

## Kret--Sjak-Shie rejection-stage adaptation (`mask_kret_filter`)

The original, peer-reviewed pipeline is:

**Mariska E. Kret; Elio E. Sjak-Shie.**
*Preprocessing pupil size data: Guidelines and code.*
**Behavior Research Methods**, volume 51, pp. 1336-1342 (2019).
Leiden University / Leiden Institute for Brain and Cognition, Netherlands.
DOI: https://doi.org/10.3758/s13428-018-1075-y

The present baseline implements its main sample-rejection stages:

1. Neighboring normalized dilation speed, threshold median + 16 MADs;
2. Extend gaps at least 75 ms long by 50 ms at each edge;
3. Two-pass trend-deviation rejection with refitting and
   reconsideration of samples rejected at the first trend pass;
4. Remove valid islands shorter than 50 ms when separated by gaps
   exceeding 40 ms.

The trend is the same robust local-linear LOWESS implementation as above;
this is a **project-specific substitution** for the MATLAB code's original
interpolated-and-smoothed trend. Its residual cutoff is median + 16 MADs,
with a 0.02-mm floor, and the starting blink mask uses HABS parameters.
The published method additionally performs interpolation, resampling,
low-pass smoothing, binocular mean synthesis and segmentation. These
steps are **not** replicated here, because the experiment compares
**sample rejection at original observed locations**; consequently this
baseline is not an exact reproduction or a claim of equivalence to the
published final processed signal.

## Comparison and claims

- The normal batch writes all nine methods into the same
  `quality_by_recording_eye.csv` table.
- The held-out validation runner writes `competitor_quality.csv`, with
  the same recording/eye/pipeline quality and retention definitions.
- `binocular_probes.csv` compares the two binocular rules and curvature
  using unilateral impulses, shared bilateral impulses and shared
  smooth responses, holding the original blink mask fixed during probes.
- `budgets.csv` deliberately preserves the **historical three-score**
  common-triples/all-valid matched-retention experiment. Other methods
  should not be reported as matched-retention competitors on the basis
  of the fixed-parameter `competitor_quality.csv` table.

All reported jump coverage is a proxy based on large raw dilation speeds,
not independently confirmed physiological artifact labels. Independent
reviewer annotation remains necessary for scientific efficacy claims.
