"""Run raw/processed MI, sample coverage, and signal roughness in batches."""

import argparse
from pathlib import Path
from joblib import effective_n_jobs

from .batch_processing import collect_recordings, select_recordings
from .batch_reporting import assemble_tables, batch_metadata, write_results
from .config import PupilConfig, SignalInformationConfig


def run_batch(data_dir, out_dir, *, layer="CURATED", participants=None,
              max_recordings=None, config=PupilConfig(), continue_on_error=False,
              signal_information_config=SignalInformationConfig(), n_jobs=8):
    """Evaluate recordings without labels, feature extraction, or model training."""
    data_dir, out_dir = Path(data_dir).resolve(), Path(out_dir).resolve()
    paths = select_recordings(data_dir, layer, participants, max_recordings)
    if out_dir == data_dir or data_dir in out_dir.parents:
        raise ValueError("Choose an output directory outside the input dataset")
    workers = min(len(paths), effective_n_jobs(n_jobs))
    print(f"Found {len(paths)} {layer} recordings; using {workers} workers.", flush=True)
    collected, errors = collect_recordings(
        paths, data_dir, config, signal_information_config, continue_on_error, workers)
    tables = assemble_tables(collected, errors)
    metadata = batch_metadata(paths, data_dir, tables, config, signal_information_config, layer)
    metadata["workers"] = workers
    return write_results(tables, out_dir, metadata)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Pupil MI, sample coverage, and signal roughness.")
    parser.add_argument("--data-dir", type=Path, required=True, help="Dataset root containing CURATED/ or PREPROCESSED/")
    parser.add_argument("--out-dir", type=Path, default=Path("out/pupillometry_batch"))
    parser.add_argument("--layer", choices=("CURATED", "PREPROCESSED"), default="CURATED")
    parser.add_argument("--participants", nargs="+", help="Optional participant IDs")
    parser.add_argument("--max-recordings", type=int, help="Optional pilot limit")
    parser.add_argument("--n-jobs", type=int, default=8, help="Workers (default: 8); -1 uses all available CPUs; 1 runs sequentially")
    parser.add_argument("--signal-mi-bin-widths-mm", type=float, nargs="+", default=(0.05, 0.1, 0.2))
    parser.add_argument("--signal-mi-spacing-s", type=float, default=0.2)
    parser.add_argument("--signal-mi-max-pairs", type=int, default=5000)
    parser.add_argument("--signal-mi-max-surrogates", type=int, default=19)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--continue-on-error", action="store_true")
    options = vars(parser.parse_args(argv))
    signal_config = SignalInformationConfig(
        bin_widths_mm=tuple(options.pop("signal_mi_bin_widths_mm")),
        sample_spacing_s=options.pop("signal_mi_spacing_s"),
        max_pairs=options.pop("signal_mi_max_pairs"),
        max_surrogates=options.pop("signal_mi_max_surrogates"), seed=options.pop("seed"))
    metadata = run_batch(**options, signal_information_config=signal_config)
    return 1 if metadata["failed_recordings"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
