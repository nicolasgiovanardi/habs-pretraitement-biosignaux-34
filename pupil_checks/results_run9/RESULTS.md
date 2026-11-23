# Historical pupil-checks results — 15 November 2026

HABS job `20261115T021021-10df0e`, commit `78a548b`. Of 354 participant
directories, 346 were analysed. This is a **legacy PREPROCESSED study**, using
held-out days (or held-out halves for single-day participants), not part of
the CURATED curvature comparison.

| Method | Residual gaze-angle measure (lower) | Left–right agreement (higher) | Median noise (lower) | Data kept |
| --- | ---: | ---: | ---: | ---: |
| raw | 0.034 | 0.697* | 0.120 | 99.8% |
| standard | 0.035 | 0.461 | 0.028 | 100% |
| gaze_linear | 0.026 | 0.466 | 0.028 | 100% |
| ours_U | 0.022 | 0.473 | 0.030 | 100% |
| ours_U_down | 0.018 | 0.495 | 0.027 | 97% |
| ours_full | 0.023 | 0.643 | 0.035 | 89% |

*The raw agreement is inflated by simultaneous blink artifacts, so it is not
directly comparable to agreement after blink cleaning.*

In this historical comparison, `ours_U_down` had the lowest median residual
gaze-angle measure while retaining about 97% of data. `ours_full` attained
higher measured binocular agreement but kept about 89% of observations and
directly rejected some disagreements. Pupil/arousal and pupil/GSR correlations
were close to zero across the evaluated methods.

These figures are descriptive historical results, not ground-truth physiological
accuracy measures. Original plots and one-off exploratory sources remain
available in Git history.
