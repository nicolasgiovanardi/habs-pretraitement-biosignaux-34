"""Command-line options for batch diagnostics, including reconstruction tests."""

import argparse
from pathlib import Path

from ..config import ReconstructionConfig, SignalInformationConfig


def main(argv=None):
    from ..batch import run_batch

    parser = argparse.ArgumentParser(description="Pupil MI, coverage, noise, and reconstruction diagnostics.")
    parser.add_argument("--data-dir", type=Path, required=True, help="Dataset root containing CURATED/ or PREPROCESSED/")
    parser.add_argument("--out-dir", type=Path, default=Path("out/pupillometry_batch"))
    parser.add_argument("--layer", choices=("CURATED", "PREPROCESSED"), default="CURATED")
    parser.add_argument("--participants", nargs="+", help="Optional participant IDs")
    parser.add_argument("--max-recordings", type=int, help="Optional pilot limit")
    parser.add_argument("--n-jobs", type=int, default=8, help="Workers; -1 uses all available CPUs")
    parser.add_argument("--signal-mi-bin-widths-mm", type=float, nargs="+", default=(0.05, 0.1, 0.2))
    parser.add_argument("--signal-mi-spacing-s", type=float, default=0.2)
    parser.add_argument("--signal-mi-max-pairs", type=int, default=5000)
    parser.add_argument("--signal-mi-max-surrogates", type=int, default=19)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--continue-on-error", action="store_true", help="Skip missing eye streams only; other errors raise")
    options = vars(parser.parse_args(argv))
    seed = options.pop("seed")
    reconstruction = ReconstructionConfig(seed=seed)
    signal_config = SignalInformationConfig(
        bin_widths_mm=tuple(options.pop("signal_mi_bin_widths_mm")),
        sample_spacing_s=options.pop("signal_mi_spacing_s"),
        max_pairs=options.pop("signal_mi_max_pairs"),
        max_surrogates=options.pop("signal_mi_max_surrogates"), seed=seed)
    metadata = run_batch(**options, signal_information_config=signal_config, reconstruction_config=reconstruction)
    return 1 if metadata["failed_recordings"] else 0
