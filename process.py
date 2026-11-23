"""HABS entry point for curated pupillometry and optional legacy checks.

RUN:
  "batch"        -> curated recording quality and synthetic-gap reconstruction
  "validation"   -> held-out masking, injections, timebase audit and review packets
  "pupil_checks" -> independent legacy gaze-angle / binocular analysis on PREPROCESSED
"""
from pathlib import Path

RUN = "validation"
MAX_RECORDINGS = None
MAX_PARTICIPANTS = None


def process(data_dir: Path, out_dir: Path) -> None:
    if RUN == "validation":
        from starting_notebooks.pupillometry.validation.run import run
        run(data_dir, out_dir)
    elif RUN == "pupil_checks":
        from pupil_checks.run import run_all
        run_all(data_dir, Path(out_dir) / "pupil_checks",
                max_participants=MAX_PARTICIPANTS, n_jobs=8)
    elif RUN == "batch":
        from starting_notebooks.pupillometry.batch import run_batch
        run_batch(data_dir, out_dir, layer="CURATED",
                  max_recordings=MAX_RECORDINGS, continue_on_error=True)
    else:
        raise ValueError(f"Unknown HABS RUN mode: {RUN!r}")
