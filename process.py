"""HABS entry point for full-dataset pupil preprocessing evaluation."""

from pathlib import Path

from starting_notebooks.pupillometry.batch import run_batch


# None processes all curated recordings; use an integer for a smoke run.
MAX_RECORDINGS = None


def process(data_dir: Path, out_dir: Path) -> None:
    """Write MI, coverage, roughness, and reconstruction errors to HABS output."""
    run_batch(data_dir, out_dir, layer="CURATED",
              max_recordings=MAX_RECORDINGS, continue_on_error=True)
