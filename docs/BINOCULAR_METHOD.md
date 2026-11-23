# Binocular differential innovation — theoretical and prior-art audit

**Status: experimental candidate, not a validated improvement or demonstrated
publication-level novelty.** The legacy result numbers remain at commit
`ffb99bcb`; adding this method changes the batch comparison protocol. It is
not used to obtain the historical four-person threshold or matched-retention
results.

## Model and exact invariance

Let two time-aligned pupil diameter signals obey

```text
x_L(t) = s(t) + a_L + b_L*t + epsilon_L(t) + A_L(t),
x_R(t) = s(t) + a_R + b_R*t + epsilon_R(t) + A_R(t).
```

Here `s` is an **arbitrary** common physiological response, `a_e+b_e*t` is
an eye-specific affine offset/drift, `epsilon_e` denotes measurement noise,
and `A_e` denotes measurement corruption. This model is an approximation:
anisocoria, asymmetric light responses, gaze foreshortening and camera geometry
can violate the equal common-response assumption.

For strictly increasing timestamps, write

```text
w_i = (t_i - t_(i-1)) / (t_(i+1) - t_(i-1)),
R_e,i = x_e,i - (1-w_i)*x_e,i-1 - w_i*x_e,i+1,
c_i = sqrt(1 + (1-w_i)^2 + w_i^2),
D_i = (R_L,i - R_R,i) / c_i.
```

**Proposition 1 (common-mode cancellation).** For any real-valued function
`s`, `R_L,i-R_R,i` does not depend on `s`, and is also invariant
under adding an arbitrary affine function to either eye. This follows from
the linearity of `R`, the identity `R[s]-R[s]=0`, and exactness of
linear interpolation on affine functions. It holds for irregular sampling.

**Limitation of attribution.** Cancellation is an exact property of the
*differential score*, not a guarantee that the subsequent per-eye assignment
is correct. With only two observed traces and unrestricted latent signal
`s(t)`, the side of corruption is non-identifiable: either observed eye can
be declared the latent signal and the other the corrupted measurement. The
implementation uses residual dominance as an **eye-attribution heuristic**,
not an identification theorem.

**Proposition 2 (one-sample impulse).** In the noiseless case, if
`A_L,j=a`, `A_R,j=0` and both vanish elsewhere, then
`D_j=a/c_j`. On a *uniform* grid the immediate neighboring differential
innovations are `-a/(2*c)`; the center absolute innovation is twice either
neighboring one. A local-maximum check therefore identifies the impulse
center, provided the thresholds permit it and valid neighboring triples exist.

**Proposition 3 (sufficient condition for correct eye attribution).**
Suppose `s` is twice differentiable with `|s''(t)| <= M` on the
neighboring interval, so its linear-interpolation residual is bounded by
`B_i=(M/2)*(t_i-t_(i-1))*(t_(i+1)-t_i)`. Let the left-eye
artifact contribute signed innovation `a` at the center, with zero
right-eye artifact innovation, and suppose the noise residuals are bounded
by `E_L` and `E_R`. Then

```text
|R_L| >= |a| - B_i - E_L,
|R_R| <= B_i + E_R.
```

The left-eye dominance condition with margin `delta` is guaranteed if
`|a| > 2*B_i + E_L + E_R + delta`. An analogous statement holds for
right-eye corruption. The code does **not** know `M`, `E_L` or `E_R`,
so this is a conditional mathematical guarantee, not a claimed performance
bound on HABS.

**Conditional Gaussian calculation (not an implemented calibration
guarantee).** If the noises are temporally independent and independent
between eyes, Gaussian with constant variances `sigma_L^2` and
`sigma_R^2`, then in the absence of eye-specific artifacts,
`D_i ~ N(0, sigma_L^2 + sigma_R^2)` (for known variances).
Hence the two-sided ideal threshold `k*sqrt(sigma_L^2+sigma_R^2)`
has tail probability `2*Phi(-k)` per tested sample before additional
selection. This is not a familywise error bound, and it does **not**
hold exactly for the implemented within-recording MAD estimator.

## Implemented rejection rule

Use only triples passing the shared blink/range mask in both eyes. Estimate
a *recording-level* differential scale:

```text
m = median(D_i),
sigma_hat = max(0.01 mm, 1.4826 * median(|D_i - m|)).
```

For a center `i`, require all of:

1. `|D_i-m| > 6*sigma_hat`;
2. `|D_i-m| > 1.25 * max(|D_(i-1)-m|, |D_(i+1)-m|)`;
3. the absolute signed interpolation residual in the selected eye exceeds
   the other eye's residual by more than 0.03 mm.

Only the heuristically selected eye's center sample is additionally masked. If fewer than
40 eligible triples exist, do not make additional binocular rejections.
Endpoints and positions next to missing data are conservatively excluded.

The constants are **predeclared engineering choices**, not optimized on the
held-out cohort or validated false-alarm guarantees. This is an unsupervised,
*transductive* per-recording scale estimate; performance depends on contamination,
temporal correlation, interocular alignment, and equal-response approximation.

The rule is intentionally insensitive to perfectly bilateral disturbances:
they are mathematically indistinguishable from a shared physiological response
under the stated model. The baseline blink mask remains essential.
It may miss sustained, balanced, and nonisolated artifacts. No method can
identify an arbitrary shared artifact from only these two traces without
additional assumptions or data.

## Evaluation protocol

Three independent competitor masks are now available:
`mask_binocular_disagreement` (direct local-median interocular discrepancy),
`mask_loess` (robust local-linear trend residuals) and
`mask_kret_filter` (Kret--Sjak-Shie-inspired rejection stages).
The direct binocular method shares the **eye-attribution heuristic** with
the innovation method, so a comparison isolates the anomaly score more
effectively than changing both score and localization at once.
See [COMPETITOR_BASELINES.md](COMPETITOR_BASELINES.md).



The main batch now includes `mask_binocular_innovation` as a sixth method,
retaining the existing five methods unchanged. The separate validation
runner writes `binocular_probes.csv` with paired per-recording synthetic
negative controls:

- isolated left-eye or right-eye spikes (target-eye detection and
  contralateral false rejection);
- equal spikes in both eyes (an identifiability stress test);
- equal smooth pupil changes in both eyes (a preservation negative control).

These probes **hold the pre-injection baseline mask fixed** to measure only
the incremental detector response; unlike the batch, they do not rerun
blink detection after injection. The previous matched-retention experiment
is left unchanged and does not include the new algorithm because it ranks
single-eye scores on a common candidate set. Any new comparative efficacy
claim requires independently reviewed labels and full-cohort results.

## Verified peer-reviewed prior art and novelty boundary

The following journal versions, author lists and institutions were checked
against publisher or PubMed records. None has a VinUniversity affiliation
or a Vietnamese institutional affiliation among the listed authors.

1. **Mariska E. Kret; Elio E. Sjak-Shie.**
   *Preprocessing pupil size data: Guidelines and code.*
   **Behavior Research Methods**, 51, 1336–1342 (2019).
   DOI: https://doi.org/10.3758/s13428-018-1075-y.
   Authors: Leiden University / Leiden Institute for Brain and Cognition,
   the Netherlands. Established MAD-based dilation-speed and trend filtering.

2. **Victor Amiot; Mattia Tomasoni; Astrid Minier; Sara Gisselbaek;
   Aki Kawasaki; Corinne Kostic.**
   *PupilMetrics: a support system for preprocessing of pupillometric data
   and extraction of outcome measures.*
   **Scientific Reports**, 14, 28775 (2024).
   DOI: https://doi.org/10.1038/s41598-024-79920-z.
   All authors: University of Lausanne / Jules-Gonin Eye Hospital,
   Switzerland. Already uses first- and second-derivative artifact thresholds:
   the original curvature baseline is not a new primitive.

3. **Sebastiaan Mathôt; Jasper Fabius; Elle Van Heusden;
   Stefan Van der Stigchel.**
   *Safe and sensible preprocessing and baseline correction of pupil-size data.*
   **Behavior Research Methods**, 50, 94–106 (2018).
   DOI: https://doi.org/10.3758/s13428-017-1007-2.
   Affiliations: University of Groningen and Aix-Marseille University
   (Mathôt); Utrecht University (Fabius, Van Heusden, Van der Stigchel).
   Describes physiological preservation and distortion risks.

4. **Marcus Nyström; Ignace T. C. Hooge; Roy S. Hessels; Richard Andersson;
   Dan Witzner Hansen; Roger Johansson; Diederick C. Niehorster.**
   *The fundamentals of eye tracking part 3: How to choose an eye tracker.*
   **Behavior Research Methods**, 57, article 67 (2025).
   DOI: https://doi.org/10.3758/s13428-024-02587-x.
   Affiliations: Lund University (Nyström, Johansson, Niehorster);
   Utrecht University (Hooge, Hessels); Tobii AB (Andersson);
   IT University of Copenhagen (Hansen). Discusses benefits and
   limitations of binocular signals for precision and artifact screening.

5. **Tom Woelders; Thomas Leenheers; Marijke C. M. Gordijn;
   Roelof A. Hut; Domien G. M. Beersma; Emma J. Wams.**
   *Melanopsin- and L-cone-induced pupil constriction is inhibited by
   S- and M-cones in humans.*
   **Proceedings of the National Academy of Sciences of the United States
   of America**, 115(4), 792–797 (2018).
   DOI: https://doi.org/10.1073/pnas.1716281115.
   Affiliations: Groningen Institute for Evolutionary Life Sciences,
   University of Groningen (all authors); Chrono@Work, Groningen
   (Gordijn), the Netherlands. The study used left–right pupil
   discrepancies to reject unreliable samples before LOESS filtering.
   Therefore **binocular disagreement is itself established prior art**;
   our differential-innovation construction must not be described as
   inventing bilateral discrepancy screening.

**Novelty assessment:** Combining signed, irregular-time, binocular
second-difference cancellation, robust per-recording scale and conservative
single-eye peak localization is a clearly specified algorithmic variant,
but every ingredient has substantial precedent. An exhaustive prior-art search
has not been performed, and an original method in the sense required by a
peer-reviewed venue has **not** been established. No empirical superiority
is asserted without re-running the full cohort and independent annotation.
