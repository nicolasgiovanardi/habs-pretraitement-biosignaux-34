# Synthetic blink recovery benchmark

Standalone (no dataset required):

    python -m starting_notebooks.pupillometry.blink_synthetic OUT

Also automatically included in RUN = "full". Default seed 42, 12
independent synthetic replicate clusters, 4000 bootstrap draws. The output
directory must be new or empty.

## Generator and comparisons

Four-second traces have baseline slow sinusoids with random phases and
additive Gaussian noise (0, .01, .03 mm SD). At 100, 200 and 400 Hz, inject
two nonoverlapping dips per trace (centers 1 and 2.8 s). A half-sample
centered raised cosine-squared dip has known support, with duration
30, 50, 100, 200, 350, 500 or 600 ms rounded to samples. Partial dips have
depth .1, .3, .6 or 1 mm and remain finite. Complete-loss disturbances use
a 1.5-mm dip with the central half missing. The entire injected interval
is the target, including finite shoulders. Durations outside the intended
blink limits are deliberate stress tests. Clean baseline, smooth Gaussian
constriction and two signed single-sample spikes are negative controls;
a flag on a spike is a blink false positive even if artifact masking is
useful for other reasons. Each replicate has the same condition grid and
each method receives exactly the same generated trace.

Methods: missing/range only; raw difference candidates plus missing/range;
duration-filtered candidates without merging or padding; duration and
merging without padding; accepted blink events alone; current complete
artifact mask; finite-window cosine-dip template with missing/range union;
gap 0 and 20 ms, padding 40 ms (compare with the unpadded and current 20-ms
variants); difference multiplier 3 or 8 at q=.95, and q=.90 or .99 at
multiplier 5. Template comparator uses correlation >=.9 and fitted
dip depth >=.15 mm at five template durations; no training. Its dip model
resembles the generator, giving it a structural advantage on partial
dips. It is not deployed as the production detector. The synthetic grid
does not isolate gap duration with purpose-built interrupted blinks;
gap sensitivity here arises only from the generated candidate patterns.
The two-sample flank requirement and exact gap units have separate
regression tests. No parameters are tuned using the synthetic results.

## Metrics

Sample truth and predictions are binary masks on the complete grid.
TP, FP, FN and TN count samples, including missing samples for which the
injected ground truth is known. Precision TP/(TP+FP), recall TP/(TP+FN),
specificity TN/(TN+FP), F1 2TP/(2TP+FP+FN), IoU TP/(TP+FP+FN),
and clean sample loss FP/(FP+TN) (1-specificity).

Event truth and predictions are half-open contiguous sample runs.
An event pair is eligible if interval IoU >= .5. Match one-to-one by
maximum cardinality and then maximum total IoU. Event precision is
matched/predicted, recall matched/true, and F1 twice matched divided by
predicted+true. Also report any-overlap event recall as a deliberately
less stringent coverage metric, mean matched IoU, and mean absolute
onset, offset and duration errors in milliseconds, conditional on
matched events. Unmatched predictions on negative-control traces give
false events per minute of negative exposure. Boundary errors on missed
events are undefined rather than zero.

Distinguish blink_events_only (accepted blink events before invalid
union/padding) from current_mask (all rejection intervals including range,
missingness and padding). The latter measures artifact-removal quality
relative to injected blink support, not an explicit blink event list.
Padding can improve coverage but reduce precision, and can join events.

## Estimation and outputs

Pool counts within each independent replicate seed and condition/method;
summaries by scenario pool across the balanced tested grid within a seed.
Compute mean defined seed-level ratios and 95% percentile bootstrap
intervals resampling independent replicate clusters. Report number of
defined seeds for every metric. Zero denominators yield undefined values;
negative-control event recall is undefined, not zero. Rates are fractions
in [0,1], not percentages. Time errors and false events/min retain units.
Intervals are pointwise and describe only generator variability; no
participant-level or real-world inference, multiple-testing claims or
paired hypothesis tests are made.

- blink_synthetic_trials.csv: seed-condition-method counts and errors.
- blink_synthetic_conditions.csv: detailed metric estimates and intervals.
- blink_synthetic_summary.csv: pooled-grid summaries by scenario/method.
- blink_synthetic_metadata.json and blink_synthetic_report.md.

The generator is illustrative, not a validated model of eyelid closure.
No natural blink annotations, eye openness or video are used. Strong
synthetic results cannot establish physiological blink sensitivity,
particularly for partial blinks that resemble genuine constriction.
