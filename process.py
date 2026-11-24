"""HABS entrypoint. Set RUN to choose one of three research workflows."""
from pathlib import Path

RUN = "batch"  # "batch", "study", "validation", "geometry"
MAX_RECORDINGS = None
MAX_GEOMETRY_RECORDINGS = 4


def process(data_dir: Path, out_dir: Path) -> None:
    if RUN == "batch":
        from starting_notebooks.pupillometry.batch import run_batch
        run_batch(data_dir, out_dir, max_recordings=MAX_RECORDINGS,
                  continue_on_error=True)
    elif RUN == "study":
        from starting_notebooks.pupillometry.study import run_study
        run_study(data_dir, out_dir)
    elif RUN == "validation":
        from starting_notebooks.pupillometry.validation.run import run
        run(data_dir, out_dir)
    elif RUN == "geometry":
        from starting_notebooks.pupillometry.geometry_report import run
        run(data_dir, out_dir, max_recordings=MAX_GEOMETRY_RECORDINGS)
    else:
        raise ValueError(f"Unknown HABS RUN mode: {RUN!r}")
