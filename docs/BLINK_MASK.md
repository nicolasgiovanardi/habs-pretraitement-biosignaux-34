# Blink mask correction (version 2)

Mask version: elapsed-gap-nonzero-diff-v2.

The pinned pymovements v0.28.0 blink detector describes an elapsed-time
minimum_gap parameter and a 95th percentile over nonzero valid consecutive
differences. Inspection of its source shows that the internal merger
compares run length in **samples**, not timestamp duration, and the
adaptive quantile excludes NaNs but includes zero differences.

Previously HABS supplied 5,000 as the minimum_gap argument, intending
microseconds; at 200 Hz that permitted gaps as long as 25 seconds, subject
to the two candidate samples required on both sides. The 500-ms maximum
event duration could then discard long merged events. Zero differences
could also collapse the automatic threshold to zero on repeated readings.

Version 2 implements the documented candidate logic explicitly in
processing/masking.py rather than calling the mismatched library function.
This does not modify the curvature operator.

## Exact rule

1. Flag nonfinite or outside-[1,9] mm samples in the independent initial
   range/nonfinite mask. Set those samples to NaN in the detector input.
2. Candidate blink samples are nonfinite or zero, or the later endpoint
   of a finite adjacent absolute difference strictly exceeding delta.
   With no explicit delta, use 5 times the empirical 95th percentile of
   finite, strictly positive absolute adjacent differences. If there are
   no positive finite differences, omit the difference rule.
3. Round the elapsed timestamps to integer microseconds as before.
   For an unflagged interior run [a,b), its right-open duration is
   t[b]-t[a]. Absorb it if duration <= 5 ms and the immediate two
   samples on each side are candidates. Do not absorb leading or
   trailing runs. A one-sample gap at 200 Hz lasts 5 ms, at 100 Hz
   lasts 10 ms, and at 400 Hz lasts 2.5 ms. This definition is explicit
   on irregular grids too. Gap zero disables merging.
4. Group consecutive candidates. Accept blink events whose endpoint
   span t[last]-t[first] is between 50 and 500 ms inclusive.
5. Union accepted blink events with the initial invalid mask. Initial
   invalid samples are retained as invalid even when the candidate
   event fails duration filtering. Expand this union by the historical
   ceil(20 ms / median sample interval) samples on each side.

The padding remains the historical approximate sample-based rule, not an
exact irregular-grid temporal dilation. The blink candidate rule is not
a direct physiological eyelid measurement or manually validated detector.
The underlying pupil-loss/difference approach follows the documented
pymovements v0.28.0 algorithm.

## Calibration and provenance

All methods share the corrected common mask. It can change eligible
curvature scores, synthetic probe selection, retention and jump coverage.
The old results remain historical measurements of the v1 pipeline, not
results of v2. The magnitude and direction of the change are unmeasured.

Keep historical 0.293-mm cutoff, q=.977 and three-point lambda=8 as
explicit reference operating points. The adaptive development runner
reselects its three-point lambda on the corrected mask. The joint
three/five-point runner compares against the historical lambda=8
reference and calibrates five-point MAD separately on the corrected
mask. No values are silently promoted to newly validated production
parameters. Joint robustness refuses an unversioned or mismatched
joint calibration directory. Version 2 external evaluation is a new
frozen reference protocol, not independent validation of the old mask.

Full runs and calibration metadata record the mask version. The full
suite must be rerun in a new output directory before drawing performance
or calibration conclusions for v2. Old and new results must not be pooled
as though the masking protocol were unchanged. No external data are
required to correct the unit error, but external generalization remains
unestablished.

Regression tests cover sample-rate dependence of gap duration, irregular
timestamps, minimum candidate flanks, zero differences, duration
filtering and preservation/padding of invalid observations.
