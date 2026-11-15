"""Command-line options for batch diagnostics, including reconstruction tests."""

import argparse
from pathlib import Path

from ..config import ReconstructionConfig


def main(argv=None):
    from ..batch import run_batch

    parser = argparse.ArgumentParser(description="Pupil coverage, noise, and reconstruction diagnostics.")
    parser.add_argument("--data-dir", type=Path, required=True, help="Dataset root containing CURATED/ or PREPROCESSED/")
    parser.add_argument("--out-dir", type=Path, default=Path("out/pupillometry_batch"))
    parser.add_argument("--layer", choices=("CURATED", "PREPROCESSED"), default="CURATED")
    parser.add_argument("--participants", nargs="+", help="Optional participant IDs")
    parser.add_argument("--max-recordings", type=int, help="Optional pilot limit")
    parser.add_argument("--n-jobs", type=int, default=-1, help="Workers (default: all available CPUs)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--continue-on-error", action="store_true", help="Skip missing eye streams only; other errors raise")
    options = vars(parser.parse_args(argv))
    seed = options.pop("seed")
    reconstruction = ReconstructionConfig(seed=seed)
    metadata = run_batch(**options, reconstruction_config=reconstruction)
    return 1 if metadata["failed_recordings"] else 0
