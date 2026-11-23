# HABS pupil inputs

The full HABS dataset is mounted at `/data` in submitted jobs.
Use the `CURATED` layer, not `PREPROCESSED`, for an artifact-detection study.
The repository includes only two P001 recordings as a local smoke-test sample.

```text
CURATED/P001/
  P001_day-1_task-artefact_multimodal.bdf
  P001_day-1_task-artefact_multimodal.record_map
  P001_day-1_metadata.json
```

Each BDF contains EEG and physiological recordings, but the experiment
reads only the oculometry stream and its sidecar record map. This includes
`pupildiameter_left` and `pupildiameter_right` in millimeters. The map
declares an effective sampling rate and onset. Do not assume the nominal
200 Hz eye-tracker rate equals the export rate.

Sampling times are uniform estimates from the BDF export endpoint,
not recovered hardware timestamps. The runner records rate discrepancies
and grid drift; neither measures actual per-sample timing error.

The complete dataset also contains emotion-video, resting-state and
artifact-instruction tasks. Task markers describe experimental context,
not independently annotated corrupted pupil samples. Refer to
[the dataset manuscript](docs/Dataset_Paper.pdf) for acquisition details.

The data may be sensitive. Keep raw traces and derived participant-level
outputs within the permissions established by the dataset agreement.
