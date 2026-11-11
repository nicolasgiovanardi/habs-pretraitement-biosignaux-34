"""HABS entry point for a three-recording pupil preprocessing smoke run."""

from pathlib import Path

from starting_notebooks.pupillometry.batch import run_batch


# Set to None after the smoke run to process all curated recordings.
MAX_RECORDINGS = 3


def process(data_dir: Path, out_dir: Path) -> None:
    """Write raw/processed MI, sample coverage, and roughness to HABS output."""
    run_batch(data_dir, out_dir, layer="CURATED",
              max_recordings=MAX_RECORDINGS, continue_on_error=False)
