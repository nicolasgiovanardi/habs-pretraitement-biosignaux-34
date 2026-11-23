"""HABS entry point.

RUN chooses what the HABS job does:
  "pupil_checks" -> compare raw / standard / gaze_linear / ours_U / ours_U_down / ours_full
                    on every PREPROCESSED participant (pupil_checks/run.py)
  "batch"        -> compare raw, mask_only, mask_speed_mad and mask_size_zscore on CURATED
"""

from pathlib import Path

RUN = "batch"

# None processes everyone; use an integer for a smoke run.
MAX_RECORDINGS = None
MAX_PARTICIPANTS = None


def process(data_dir: Path, out_dir: Path) -> None:
    if RUN == "pupil_checks":
        from pupil_checks.run import run_all
        run_all(data_dir, Path(out_dir) / "pupil_checks", max_participants=MAX_PARTICIPANTS, n_jobs=8)
    else:
        from starting_notebooks.pupillometry.batch import run_batch
        run_batch(data_dir, out_dir, layer="CURATED",
                  max_recordings=MAX_RECORDINGS, continue_on_error=True)
