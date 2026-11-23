# Legacy pupil-checks study

This optional, independent analysis operates on `PREPROCESSED` recordings.
It is **not** imported by the main `batch` or `validation` pipeline and was
not part of the November 23 curvature comparison.

The older experiment compares `raw`, `standard`, `gaze_linear`,
`ours_U`, `ours_U_down`, `ours_full`, `shared_U` and `shared_U_down`
on held-out segments. It reports binocular agreement, gaze-angle dependence,
noise, sample retention, and associations with arousal/GSR. The shared-U
variants derive a correction from other participants.

## Run

For HABS, set `RUN = "pupil_checks"` in the root `process.py`; the default
remains `batch`. For local runs:

```bash
python -m pupil_checks.run --data-dir sample --out-dir out/pupil_checks --max-participants 3
python -m pupil_checks.make_plots --results out/pupil_checks
```

The runner writes `summary.csv`, `summary.txt`, `per_method.csv`,
`per_person.csv`, `trials.csv`, `coefs.csv`, `artefact_timing.csv`,
`errors.csv` and `run_metadata.json`. Plots can be regenerated from those
CSV outputs with `make_plots.py`.

See [historical run results](results_run9/RESULTS.md) for the November 15
study. Earlier exploratory notebooks, local one-off scripts and generated
plot images were removed from the current tree; they remain in Git history.
