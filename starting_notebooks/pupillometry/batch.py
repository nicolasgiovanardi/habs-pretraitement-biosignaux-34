"""Process a dataset sequentially and expose the command-line entry point."""

import argparse
from dataclasses import asdict
from importlib.metadata import version
import json
from pathlib import Path
import platform

import numpy as np
import pandas as pd

from .config import PIPELINES, InformationConfig, PupilConfig, config_dict
from .decoding import evaluate_decodability
from .diagnostics import quality_summary, reconstruction_check
from .features import build_trial_features
from .information import feature_information, prediction_information
from .io import discover_recordings, load_pupil_recording
from .preprocessing import clean_pupil


def run_batch(data_dir, out_dir, *, layer="CURATED", participants=None,
              max_recordings=None, config=PupilConfig(), skip_decoding=False,
              skip_mi=False, skip_reconstruction=False, mi_max_surrogates=99,
              permutations=20, seed=42, continue_on_error=False):
    """Run the notebook's analyses while keeping only one recording in memory.

    Only small trial-feature tables are retained across recordings. CSV outputs
    contain full results; plots and Jupyter are not required. Processing errors
    stop the run unless continue_on_error is explicitly enabled.
    """
    data_dir, out_dir = Path(data_dir).resolve(), Path(out_dir).resolve()
    paths = discover_recordings(data_dir, layer)
    if participants:
        requested = set(participants)
        missing = requested - {p.parent.name for p in paths}
        if missing:
            raise FileNotFoundError(f"No {layer} recordings for participants: {sorted(missing)}")
        paths = [p for p in paths if p.parent.name in requested]
    if max_recordings is not None:
        if max_recordings < 1:
            raise ValueError("max_recordings must be positive")
        paths = paths[:max_recordings]
    if not paths:
        raise FileNotFoundError(f"No multimodal BDF recordings under {data_dir / layer}")
    if out_dir == data_dir or data_dir in out_dir.parents:
        raise ValueError("Choose an output directory outside the input dataset")

    label_path = data_dir / "labels_train.csv"
    labels = pd.read_csv(label_path, na_values=["TESTSUBJECT"]) if label_path.is_file() else pd.DataFrame()
    if not labels.empty:
        numeric = ["day", "start_marker", "end_marker", config.target]
        required = {"participant_id", "video", *numeric}
        missing = required - set(labels)
        if missing:
            raise ValueError(f"Labels lack columns: {sorted(missing)}")
        for column in numeric + ["flagged_outliers"]:
            if column in labels:
                labels[column] = pd.to_numeric(labels[column], errors="coerce")
        labels = labels.dropna(subset=["day", "start_marker", "end_marker"])

    inventory, quality, reconstruction, feature_tables, audit_tables, errors = [], [], [], [], [], []
    reconstruction_rng = np.random.default_rng(seed)
    print(f"Found {len(paths)} {layer} recordings; processing one at a time.", flush=True)
    if labels.empty:
        print("No training labels available; quality and reconstruction analyses will run.", flush=True)
    for index, path in enumerate(paths, 1):
        print(f"[{index}/{len(paths)}] {path.relative_to(data_dir)}", flush=True)
        rec = None
        try:
            rec = load_pupil_recording(path)
            local_quality = []
            for pipeline in PIPELINES:
                cleaned = clean_pupil(rec.samples, pipeline, config)
                local_quality.extend(quality_summary(rec, cleaned, pipeline))
                del cleaned
            local_reconstruction = (pd.DataFrame() if skip_reconstruction else
                                    reconstruction_check([rec], config, rng=reconstruction_rng))
            local_features, local_audit = (build_trial_features([rec], labels, config)
                                          if not labels.empty else (pd.DataFrame(), pd.DataFrame()))
            inventory.append({"participant": rec.participant, "day": rec.day, "task": rec.task,
                              "samples": len(rec.samples), "duration_s": rec.info["end_s"],
                              "effective_rate_hz": rec.info["effective_rate_hz"],
                              "reconstructed_rate_hz": rec.info["reconstructed_rate_hz"],
                              "rate_discrepancy_percent": rec.info["rate_discrepancy_percent"],
                              "export_padding_removed_per_channel": rec.channels.export_padding_removed.max(),
                              "events": len(rec.events),
                              "recording": path.stem})
            quality.extend(local_quality)
            if not local_reconstruction.empty:
                reconstruction.append(local_reconstruction)
            if not local_features.empty:
                feature_tables.append(local_features)
            if not local_audit.empty:
                audit_tables.append(local_audit)
        except Exception as exc:
            if not continue_on_error:
                raise
            errors.append({"recording": str(path.relative_to(data_dir)),
                           "error_type": type(exc).__name__, "message": str(exc)})
            print(f"  Skipped: {type(exc).__name__}: {exc}", flush=True)
        finally:
            # Release the recording's eye-sample table before loading the next.
            del rec
    if not inventory:
        raise RuntimeError(f"All {len(paths)} recordings failed: {errors}")

    features = pd.concat(feature_tables, ignore_index=True) if feature_tables else pd.DataFrame()
    reconstruction = pd.concat(reconstruction, ignore_index=True) if reconstruction else pd.DataFrame()
    tables = {"recordings": pd.DataFrame(inventory),
              "quality_by_recording_eye": pd.DataFrame(quality),
              "trial_features": features,
              "trial_audit": pd.concat(audit_tables, ignore_index=True) if audit_tables else pd.DataFrame(),
              "reconstruction_tests": reconstruction,
              "processing_errors": pd.DataFrame(errors, columns=["recording", "error_type", "message"])}
    if not reconstruction.empty:
        tables["reconstruction_summary"] = reconstruction.groupby(["pipeline", "gap_s"]).agg(
            recovered_fraction=("recovered_fraction", "mean"), rmse_mm=("rmse_mm", "mean"),
            tested_gaps=("recovered_fraction", "size"), gaps_with_predictions=("rmse_mm", "count"),
        ).reset_index()
    predictions = pd.DataFrame()
    if not skip_decoding:
        print("Evaluating participant-held-out decoding...", flush=True)
        scores, predictions, folds, _ = evaluate_decodability(features, permutations=permutations, seed=seed)
        tables.update(decoding_scores=scores, held_out_predictions=predictions, fold_audit=folds)
        if not scores.empty:
            tables["decoding_summary"] = scores.groupby(["pipeline", "feature_set"]).agg(
                folds=("held_out_participant", "nunique"), mae=("mae", "mean"),
                r2=("r2", "mean"), spearman_rho=("spearman_rho", "mean"),
                shuffled_train_mae_median=("shuffled_train_mae_median", "mean"),
            ).reset_index()
    mi_config = InformationConfig(max_surrogates=mi_max_surrogates, seed=seed)
    if not skip_mi:
        print("Estimating within-recording mutual information...", flush=True)
        feature_mi, feature_audit = feature_information(features, PIPELINES, config=mi_config)
        prediction_mi, prediction_audit = prediction_information(predictions, config=mi_config)
        tables.update(feature_mutual_information=feature_mi, feature_mutual_information_audit=feature_audit,
                      prediction_mutual_information=prediction_mi, prediction_mutual_information_audit=prediction_audit)

    out_dir.mkdir(parents=True, exist_ok=True)
    # Do not emit blank, unparseable CSVs for analyses with no applicable rows.
    written = []
    for name, table in tables.items():
        if len(table.columns):
            table.to_csv(out_dir / f"{name}.csv", index=False)
            written.append(f"{name}.csv")
    metadata = {"layer": layer, "data_dir": str(data_dir), "config": config_dict(config),
                "seed": seed, "permutations": permutations, "mi_config": asdict(mi_config),
                "skip_decoding": skip_decoding, "skip_mi": skip_mi,
                "skip_reconstruction": skip_reconstruction,
                "requested_recordings": [str(p.relative_to(data_dir)) for p in paths],
                "processed_recordings": len(inventory), "failed_recordings": len(errors),
                "trial_feature_rows": len(features), "csv_files": written,
                "python": platform.python_version(),
                "packages": {p: version(p) for p in ("numpy", "pandas", "scipy", "scikit-learn", "pyedflib")}}
    (out_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2))
    print(f"Saved {len(written)} CSVs to {out_dir}", flush=True)
    print(f"Completed {len(inventory)} recordings; {len(errors)} failures; {len(features)} trial/workflow rows.", flush=True)
    return metadata


def main(argv=None):
    """Command-line entry point for processing a local dataset folder."""
    parser = argparse.ArgumentParser(description="Batch pupillometry analysis without Jupyter.")
    parser.add_argument("--data-dir", type=Path, required=True, help="Dataset root containing CURATED/ and labels_train.csv")
    parser.add_argument("--out-dir", type=Path, default=Path("out/pupillometry_batch"))
    parser.add_argument("--layer", choices=("CURATED", "PREPROCESSED"), default="CURATED")
    parser.add_argument("--participants", nargs="+", help="Optional participant IDs, e.g. P001 P002 P004")
    parser.add_argument("--max-recordings", type=int, help="Optional limit for a small pilot run")
    parser.add_argument("--target", choices=("rating_arousal", "rating_valence", "rating_dominance"), default="rating_arousal")
    parser.add_argument("--skip-decoding", action="store_true", help="Skip Ridge models and prediction MI")
    parser.add_argument("--skip-mi", action="store_true", help="Skip all mutual information estimation")
    parser.add_argument("--skip-reconstruction", action="store_true", help="Skip artificial-gap recovery tests")
    parser.add_argument("--mi-max-surrogates", type=int, default=99, help="Maximum cyclic-label shifts per MI estimate")
    parser.add_argument("--permutations", type=int, default=20, help="Shuffled-training-label controls for decoding")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--continue-on-error", action="store_true", help="Log failed recordings and process the others")
    args = parser.parse_args(argv)
    if args.mi_max_surrogates < 1 or args.permutations < 0:
        parser.error("MI surrogates must be positive and decoding permutations nonnegative")
    options = vars(args)
    target = options.pop("target")
    metadata = run_batch(**options, config=PupilConfig(target=target))
    return 1 if metadata["failed_recordings"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
