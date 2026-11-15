# Results: full dataset (HABS runs #9 and #10)

Job `20261115T021021-10df0e` (commit `78a548b`), repeated in run #10 with identical numbers.
354 participants found, **346 analysed**, ~3 min. Held-out: learn on day 1, test on day 2
(or first half -> second half). "Beats standard" = people where the method is better than the standard pipeline.

| Method | Eye angle left (lower better) | Beats standard | Left-right agreement | Beats standard | Noise (lower better) | Data kept |
| --- | --- | --- | --- | --- | --- | --- |
| raw | 0.034 | 209/346 | 0.697* | 280/346* | 0.120 | 99.8% |
| standard | 0.035 | - | 0.461 | - | 0.028 | 100% |
| gaze_linear (baseline) | 0.026 | 221/346 | 0.466 | 205/346 | 0.028 | 100% |
| ours_U | 0.022 | 232/346 | 0.473 | 203/346 | 0.030 | 100% |
| **ours_U_down** | **0.018** | **250/346** | 0.495 | 246/346 | **0.027** | 97% |
| ours_full | 0.023 | 222/346 | **0.643** | **295/346** | 0.035 | 89% |

\* Raw looks best on left-right agreement only because both eyes blink together, and the shared blink dips
make the eyes look like they agree. Use this metric only to compare blink-cleaned methods (standard vs ours).

## Main result

**ours_U_down removes about half of the fake pupil change caused by where people look**
(standard 0.035 -> 0.018), without adding noise and dropping only 3% of the data. The straight-line gaze
correction removes only about a quarter (0.026).

![Eye angle left and trade-off](02_geometry_and_tradeoff.png)

![Methods vs standard](01_methods_beat_standard.png)

## What works
- **ours_U_down is best overall**: least eye angle left, better left-right agreement for 246/346, same noise as standard, 3% data dropped.
- **U shape beats the straight-line gaze correction.**
- **ours_full** has the biggest left-right gain (295/346), but part of it is built in (it drops moments where the eyes disagree) and it drops 11% of data.
- **Body ruler**: left-right gap ~2x bigger when eye distance is off, for 324/344 people (median ratio 1.93). Eye distance is almost always 63.0 mm, so the tracker likely assumes it.
- **Artefact timing**: 145/221 people move eyes left/right later than the marked window (134/221 up/down), peak ~10 s after the marker.
- **Bad recordings**: P028 (eyes differ >0.4 mm 91% of time), P029 (64%), P094 (46%), P020 (21%), P130 (L-R r = 0.13).
- Data quality: 98% valid pupil in videos, left-right r = 0.83 median, ~3% time looking far down.

![Per-person checks](03_per_person_checks.png)

## What does not work
- Pupil response per video vs arousal rating / GSR: r ~ 0.01 for every method, ~0 after crowd brightness removal.
  The gain is cleaner signal, not emotion prediction.

![Arousal and GSR](04_arousal_gsr.png)
