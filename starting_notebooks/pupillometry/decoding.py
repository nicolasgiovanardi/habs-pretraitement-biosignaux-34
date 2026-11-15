"""Run pupil-rating decoding: python -m starting_notebooks.pupillometry.decoding."""

import argparse
from dataclasses import asdict
from importlib.metadata import version
import json
from pathlib import Path

from joblib import Parallel, delayed, effective_n_jobs, parallel_config
import pandas as pd

from .config import PupilConfig
from .batch_jobs.cross_validation import decoding_scores, grouped_predictions
from .data.discovery import discover_recordings
from .data.features import align_labels, pupil_features, FEATURES
from .data.metadata import MissingOculometryError


def video_features(path, config):
    print(f"Extracting {path.name}", flush=True)
    try:
        return pupil_features(path, config), None
    except MissingOculometryError as exc:
        return None, {"recording": path.name, "error_type": type(exc).__name__, "message": str(exc)}


def run_decoding(data_dir, out_dir, *, layer="CURATED", labels_path=None, n_splits=5,
                 n_jobs=-1, config=PupilConfig()):
    data_dir, out_dir = Path(data_dir).resolve(), Path(out_dir).resolve()
    if out_dir == data_dir or data_dir in out_dir.parents:
        raise ValueError("Choose output outside the input dataset")
    labels_path = Path(labels_path) if labels_path else data_dir / "labels_train.csv"
    labels = pd.read_csv(labels_path)
    paths = [p for p in discover_recordings(data_dir, layer) if "task-emotion-video_" in p.name]
    if not paths:
        raise FileNotFoundError("No emotion-video recordings found")
    workers = min(len(paths), effective_n_jobs(n_jobs))
    with parallel_config(backend="loky", inner_max_num_threads=1):
        results = Parallel(n_jobs=workers)(delayed(video_features)(p, config) for p in paths)
    errors = [error for _, error in results if error]
    frames = [frame for frame, error in results if not error]
    if not frames:
        raise ValueError(f"No video recordings have eye streams: {errors}")
    features = align_labels(pd.concat(frames, ignore_index=True), labels, config)
    out_dir.mkdir(parents=True, exist_ok=True)
    features.to_csv(out_dir / "decoding_features.csv", index=False)
    pd.DataFrame(errors, columns=["recording", "error_type", "message"]).to_csv(out_dir / "processing_errors.csv", index=False)
    predictions = grouped_predictions(features, n_splits)
    scores = decoding_scores(predictions)
    predictions.to_csv(out_dir / "decoding_predictions.csv", index=False)
    scores.to_csv(out_dir / "decoding_scores.csv", index=False)
    metadata = {"layer": layer, "labels": str(labels_path), "config": asdict(config),
                "workers": workers, "requested_folds": n_splits, "features": FEATURES,
                "protocol": "separate participant/video GroupKFold; identical common trial set",
                "model": "training-fold median imputation, StandardScaler, Ridge(alpha=1)",
                "baseline": "training-fold mean rating", "timestamp_source": "estimated BDF timeline",
                "processed_recordings": len(frames), "missing_eye_recordings": len(errors),
                "packages": {p: version(p) for p in ("numpy", "pandas", "scipy", "scikit-learn", "joblib", "pymovements", "pyedflib")}}
    (out_dir / "decoding_metadata.json").write_text(json.dumps(metadata, indent=2))
    print(scores[scores.fold.eq("pooled")].to_string(index=False), flush=True)
    return scores


def main():
    parser = argparse.ArgumentParser(description="Grouped pupil valence/arousal regression")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--labels-path", type=Path)
    parser.add_argument("--layer", choices=("CURATED", "PREPROCESSED"), default="CURATED")
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--n-jobs", type=int, default=-1)
    run_decoding(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
