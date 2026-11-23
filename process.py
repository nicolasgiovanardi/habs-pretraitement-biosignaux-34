"""Single HABS entry point for the pupil-masking experiment."""
from pathlib import Path

from starting_notebooks.pupillometry.batch import run_batch


def process(data_dir: Path, out_dir: Path) -> None:
    run_batch(data_dir, out_dir, continue_on_error=True)
