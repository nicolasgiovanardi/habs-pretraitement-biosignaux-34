# pupil_checks

Compares eight pupil cleaning methods on every PREPROCESSED participant, on held-out data
(learn on day 1, test on day 2; people with one video day: first half → second half).

| Method | What it does |
| --- | --- |
| `raw` | only impossible values removed |
| `standard` | blink edges removed, gaps < 0.5 s filled, 100 ms smoothing |
| `gaze_linear` | standard + straight-line gaze correction (baseline) |
| `ours_U` | standard + U-shape eye-angle correction |
| `ours_U_down` | ours_U + drop moments looking far down (eyelid), per-session threshold (gaze_y > 2.5 robust SD) |
| `ours_full` | ours_U_down + better eye + drop body-ruler / one-eye / fast-head moments |
| `shared_U` | like ours_U, but the correction is the median of everyone else's: no training day from this person |
| `shared_U_down` | shared_U + drop moments looking far down |

The `shared_*` methods answer "does the fix work on a new person?". Each person's own correction is
fitted first; a person is then corrected with the median of the other people's corrections, with gaze
scaled by the test session itself, so nothing is learned from their training part. They are scored on
the same held-out part as the other methods.

Metrics per method: geometry left in the pupil, left-right agreement, noise, data kept,
reaction at video start, and pooled per-video pupil vs arousal / GSR, plus arousal after
removing brightness with the crowd (other people's average response to the same video).
Per-person checks: data availability, left-right agreement, eye distance (body ruler),
time looking down, and when eye movements happen after the artefact markers.
Artefact windows: for the four instructed movements (eyes left/right, eyes up/down, turn head,
tilt head), how much of the movement falls inside the 5 s marked window, when it really starts
and ends, and how it splits over the 5 s blocks after the marker (`artefact_timing.csv`,
`artefact_timing.png`).

Full-dataset results: [results_run9/RESULTS.md](results_run9/RESULTS.md)  
How we got here (first checks on 1-10 people): [exploration/](exploration/README.md)

## Run on HABS

`process.py` has `RUN = "pupil_checks"`. Set `MAX_PARTICIPANTS = 5` for a smoke run,
`None` for everyone. Push to `main`, then Actions → HABS → Run workflow.
Results land in `pupil_checks/` in the job output (`habs ls`).

## Run locally

```bash
python -m pupil_checks.run --data-dir ./sample --out-dir ./out/pupil_checks --max-participants 3
python -m pupil_checks.make_plots --results ./out/pupil_checks
```

`make_plots` needs matplotlib, so it runs on your own computer from the downloaded results,
not inside the job.

Outputs: `summary.txt`, `summary.csv`, `per_method.csv`, `per_person.csv`, `trials.csv`,
`coefs.csv`, `artefact_timing.csv`, `errors.csv`, `run_metadata.json`. No recordings or cleaned signals are written.
