# Results: full dataset (HABS run #9)

Job `20261115T021021-10df0e`, commit `78a548b`. 354 participants found, **346 analysed**, 191 s.
Held-out: learn on day 1, test on day 2 (or first half -> second half).
"Beats standard" = people where the method is better than the standard pipeline.

| Method | Eye angle left (lower better) | Beats standard | Left-right agreement | Beats standard | Less noise than standard | Data kept |
| --- | --- | --- | --- | --- | --- | --- |
| gaze_linear (baseline) | 0.026 | 221/346 | 0.466 | 205/346 | 83/346 | 100% |
| ours_U | 0.022 | 232/346 | 0.473 | 203/346 | 33/346 | 100% |
| **ours_U_down** | **0.018** | **250/346** | 0.495 | 246/346 | 145/346 | 97% |
| ours_full | 0.023 | 222/346 | **0.643** | **295/346** | 54/346 | 89% |

## What works
- **ours_U_down is best overall**: least eye angle left, better left-right agreement for 246/346, only 3% data dropped.
- **U shape beats the straight-line gaze correction.**
- **ours_full** has the biggest left-right gain (295/346), but part of it is built in (it drops moments where the eyes disagree) and it drops 11% of data.
- **Body ruler**: left-right gap ~2x bigger when eye distance is off, for 324/344 people (median ratio 1.93). Eye distance is almost always 63.0 mm, so the tracker likely assumes it.
- **Artefact timing**: 145/221 people move eyes left/right later than the marked window (134/221 up/down), peak ~10 s after the marker.
- **Bad recordings**: P028 (eyes differ >0.4 mm 91% of time), P029 (64%), P094 (46%), P020 (21%), P130 (L-R r = 0.13).
- Data quality: 98% valid pupil in videos, left-right r = 0.83 median, ~3% time looking far down.

## What does not work
- Pupil response per video vs arousal rating / GSR: r ~ 0.01 for every method, ~0 after crowd brightness removal.
  The gain is cleaner signal, not emotion prediction.

## Plots
- `01_methods_beat_standard.png` - % of people where each method beats standard (geometry, left-right, noise)
- `02_geometry_and_tradeoff.png` - eye angle left per method, and agreement vs data kept
- `03_per_person_checks.png` - body ruler + timing across people, worst recordings
- `04_arousal_gsr.png` - pupil vs arousal / GSR, all ~0

Note: the raw/standard rows were cut off in the job log; fixed in run.py for the next run.
