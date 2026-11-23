# Binocular differential innovation

Let the synchronized pupil traces satisfy

\[
x_e(t)=s(t)+a_e+b_e t+\varepsilon_e(t)+A_e(t),\quad e\in\{L,R\},
\]

where \(s\) is a common physiological response, \(\varepsilon_e\)
measurement noise, and \(A_e\) a potential eye-specific artifact.
For strictly increasing times, define

\[
w_i=\frac{t_i-t_{i-1}}{t_{i+1}-t_{i-1}},\qquad
R_{e,i}=x_{e,i}-(1-w_i)x_{e,i-1}-w_i x_{e,i+1},
\]

\[
D_i=\frac{R_{L,i}-R_{R,i}}{\sqrt{1+(1-w_i)^2+w_i^2}}.
\]

## Exact property

Linearity gives \(R_i[s]-R_i[s]=0\), and interpolation is exact
on affine signals. Therefore \(D_i\) cancels any *identical* shared
signal and any per-eye affine offset or drift, also on irregular grids.
On a uniform grid, a single-eye impulse has a central differential
innovation twice the magnitude of either neighboring differential
innovation, in the absence of noise.

## Decision rule

Only triples valid in both eyes are eligible. With median \(m\), set

\[
\widehat\sigma=\max(0.01,1.4826\,\operatorname{median}_i|D_i-m|)
\]

(millimeters). A center must exceed \(6\widehat\sigma\), be at
least 1.25 times the score of each adjacent center, and have one eye's
absolute signed innovation exceed the other by 0.03 mm. Only that eye
is masked. Fewer than 40 usable triples means no additional rejection.

## Limits

**Eye attribution is heuristic, not identifiable** from the two traces
under an unrestricted shared-signal model. Perfectly shared artifacts
are indistinguishable from shared physiology. Uncorrelated-noise
calibrations do not automatically apply to within-recording MAD or
temporally correlated, gaze-dependent errors. Synthetic spikes and
raw-speed jump proxies are not independently annotated real artifacts.
Fixed thresholds are exploratory; no superiority claim follows.

The direct-disagreement baseline uses a centered one-second rolling
median of \(x_L-x_R\), with the same eye-attribution heuristic.
The curvature baseline uses \(|R_{e,i}|>0.293\) mm per eye.

Original longer methodological discussion and comparator audits remain
in the repository history.

## Other comparison rules

All variants share the range/nonfinite/blink mask. Speed-MAD rejects samples
with excessive neighboring dilation speed; size z-score flags extreme
within-recording diameters when variance is sufficiently high. Robust LOESS
uses two-pass local-linear fitting and rejects large deviations. The
Kret-inspired variant applies speed rejection, margin padding, trend filtering,
and isolated-island removal. It is **not** the complete published reconstruction
pipeline. All nine methods are compared at fixed parameters and different
retention rates; no matched-retention or ground-truth superiority claim follows.
