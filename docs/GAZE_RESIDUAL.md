# Gaze error left after CLEAR

The report lists as a limitation that a slowly changing measurement error caused
by gaze position may escape CLEAR (Hayes & Petrov, 2016). CLEAR only rejects
samples, so any gaze effect on accepted values stays in its output. This
experiment measures how much, and tests one simple optional correction.

## Method

Per recording and eye, on CLEAR output (emotion-video, CURATED):

1. Decimate to 50 Hz and remove slow drift with a 5 s running median.
2. Fit `pupil ~ u + u^2 + v + v^2` on the **first half** of the recording,
   where `u, v` are gaze x/y centred and scaled on that half (U-shape, because
   the pupil looks smaller when the eye turns either way).
3. On the **second half**, subtract the fitted gaze term. No samples are added
   or removed; CLEAR-rejected samples stay missing.

## Numbers (second half only)

| Column | Meaning |
|---|---|
| `gaze_r2_clear` | share of drift-free pupil variance gaze still explains after CLEAR |
| `gaze_r2_corrected` | the same after the correction (lower = less gaze error left) |
| `removed_variance_pct` | how much variance the correction takes out; a large value would risk removing physiology |
| `roughness_*` | median absolute sample-to-sample change; checks the correction adds no noise |
| `lr_r_*` | left-right correlation; context only, because gaze affects both eyes alike |
| `clear_retained_pct` | CLEAR retention for the same recording-eye |

## Run

    python -m src.experiments.gaze_residual /data out/gaze_residual --n-jobs 8

On HABS set `RUN = "gaze_residual"` in `process.py`. Add `--layer PREPROCESSED`
or `--max-recordings 5` locally.

## Limits

Gaze and physiology can co-vary (e.g. looking at a bright part of the screen),
so a removed component is not proven to be pure measurement error. The
correction is therefore reported as an optional step after CLEAR, not part of it.
Time-of-recording halves avoid any dependence on the misaligned video timestamps.
