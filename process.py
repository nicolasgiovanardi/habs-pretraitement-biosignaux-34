"""HABS entrypoint: batch, held-out validation, or pupil geometry diagnostics."""
from pathlib import Path

RUN = "batch"
MAX_RECORDINGS = None
MAX_GEOMETRY_RECORDINGS = 4


def process(data_dir: Path, out_dir: Path) -> None:
    if RUN == "validation":
        from starting_notebooks.pupillometry.validation.run import run
        run(data_dir, out_dir)
    elif RUN == "geometry":
        from starting_notebooks.pupillometry.geometry_report import run
        run(data_dir, out_dir, layer="CURATED", task="artefact",
            max_recordings=MAX_GEOMETRY_RECORDINGS)
    elif RUN == "batch":
        from starting_notebooks.pupillometry.batch import run_batch
        run_batch(data_dir, out_dir, layer="CURATED",
                  max_recordings=MAX_RECORDINGS, continue_on_error=True)
    else:
        raise ValueError(f"Unknown HABS RUN mode: {RUN!r}")
