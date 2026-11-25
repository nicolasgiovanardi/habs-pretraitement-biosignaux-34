"""Frozen evaluation of HABS-derived curvature methods on a new cohort."""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config

from .adaptive_experiments import (FIXED, MAD, QUANTILE, evaluate_eye,
                                   paired_differences, summarize)
from ..config import EYES
from ..frozen_curvature import MAD_MULTIPLIER, PROTOCOL_ID, frozen_config

CANDIDATES = (("fixed", FIXED, None), ("quantile", QUANTILE, None),
              ("mad_selected", MAD, MAD_MULTIPLIER))
COLUMNS = ("time_s", "pupildiameter_left", "pupildiameter_right")


def read_manifest(path):
    """Validate declared provenance and a locked recording inventory.

    This cannot independently establish that the declared subjects are new.
    """
    path = Path(path).resolve()
    raw = path.read_bytes()
    manifest = json.loads(raw)
    if not isinstance(manifest, dict):
        raise ValueError("Manifest must be a JSON object")
    if manifest.get("protocol_id") != PROTOCOL_ID:
        raise ValueError(f"Manifest protocol_id must be {PROTOCOL_ID}")
    for name in ("cohort_id", "provenance", "participant_independence_basis",
                 "sampling_time_source", "diameter_measurement_source"):
        if not isinstance(manifest.get(name), str) or not manifest[name].strip():
            raise ValueError(f"Required manifest field: {name}")
    if (manifest.get("independent_of_habs") is not True
            or manifest.get("previously_used_for_method_development") is not False):
        raise ValueError("External cohort must be declared independent and previously unused")
    if manifest.get("time_unit") != "s" or manifest.get("diameter_unit") != "mm":
        raise ValueError("Inputs must already be time in seconds and diameter in mm")
    records = manifest.get("recordings")
    if not isinstance(records, list) or not records:
        raise ValueError("Manifest needs a nonempty recordings list")
    seen, files, hashes = set(), set(), set()
    checked = []
    for item in records:
        if not isinstance(item, dict):
            raise ValueError("Recording entry must be an object")
        for field in ("participant", "recording", "path", "sha256"):
            if not isinstance(item.get(field), str) or not item[field].strip():
                raise ValueError(f"Required recording field: {field}")
        p = Path(item["path"])
        source = (path.parent/p).resolve()
        if p.is_absolute() or path.parent not in source.parents or source.suffix.lower() != ".csv":
            raise ValueError("Use CSV paths relative to the manifest directory")
        if not source.is_file():
            raise FileNotFoundError(source)
        key = (item["participant"], item["recording"])
        digest = item["sha256"].lower()
        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError("Recording sha256 must contain 64 hex digits")
        if key in seen or source in files or digest in hashes:
            raise ValueError("Duplicate recording ID, path or content hash")
        seen.add(key)
        files.add(source)
        hashes.add(digest)
        checked.append((item["participant"], item["recording"], source, digest))
    if len({r[0] for r in checked}) < 2:
        raise ValueError("External evaluation requires at least two distinct participants")
    return manifest, hashlib.sha256(raw).hexdigest(), sorted(checked)


def load_locked_recording(source, expected_hash):
    """Validate exact bytes before reading; no interpolation or unit conversion."""
    raw = source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_hash:
        raise ValueError(f"Content hash mismatch: {source.name}")
    frame = pd.read_csv(io.BytesIO(raw), usecols=list(COLUMNS))
    data = frame[list(COLUMNS)].to_numpy(dtype=float)
    t, left, right = data.T
    if len(t) < 2 or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError(f"Need finite strictly increasing timestamps: {source.name}")
    if np.isinf(data[:,1:]).any() or not np.isfinite(data[:,1:]).any():
        raise ValueError(f"Need finite diameter observations or NaN missing values: {source.name}")
    return t, left, right


def evaluate_locked(record, config):
    person, recording, source, digest = record
    t, left, right = load_locked_recording(source, digest)
    rows = []
    for eye, values in zip(EYES, (left, right), strict=True):
        rows.extend(dict(participant=person, recording=recording, eye=eye,
                         **r) for r in evaluate_eye(t, values, config, CANDIDATES))
    return rows


def run(manifest_path, out_dir, *, n_jobs=3):
    manifest_path, out = Path(manifest_path).resolve(), Path(out_dir).resolve()
    if n_jobs < 1:
        raise ValueError("n_jobs must be positive")
    if out == manifest_path.parent or manifest_path.parent in out.parents:
        raise ValueError("Use an output directory outside the input cohort")
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError("External results require a new or empty output directory")
    manifest, manifest_hash, records = read_manifest(manifest_path)
    config = frozen_config()
    started = datetime.now(timezone.utc).isoformat()
    with parallel_config(backend="loky", inner_max_num_threads=1):
        blocks = Parallel(n_jobs=n_jobs)(delayed(evaluate_locked)(r, config) for r in records)
    frame = pd.DataFrame([r for block in blocks for r in block])
    summary, people = summarize(frame)
    differences = pd.DataFrame(paired_differences(people, seed=42, repeats=4000))
    # The original development targets are descriptive checks, not a new
    # optimization or a formal noninferiority test on external participants.
    summary["retention_target_met"] = summary.retention_pct >= 97.
    summary["pulse_target_met"] = summary.pulse_rejection_pct <= .1
    summary["both_targets_met"] = summary.retention_target_met & summary.pulse_target_met
    try:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"],
                    text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = None
    metadata = dict(protocol_id=PROTOCOL_ID, started_utc=started, git_commit=revision,
                    cohort_id=manifest["cohort_id"], provenance=manifest["provenance"],
                    independence_basis=manifest["participant_independence_basis"],
                    independence_status="declared_by_data_provider_not_independently_verified",
                    input_manifest_sha256=manifest_hash, recordings=len(records),
                    participants=frame.participant.nunique(), config=asdict(config),
                    calibration_cohort="HABS", calibration_on_external_data=False,
                    bootstrap_repeats=4000, bootstrap_seed=42,
                    sampling_time_source=manifest["sampling_time_source"],
                    diameter_measurement_source=manifest["diameter_measurement_source"])
    out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out/"external_recordings.csv", index=False)
    people.to_csv(out/"external_participants.csv", index=False)
    summary.to_csv(out/"external_summary.csv", index=False)
    differences.to_csv(out/"external_paired_differences.csv", index=False)
    pd.DataFrame([dict(participant=p, recording=r, sha256=h)
                  for p,r,_,h in records]).to_csv(out/"external_inventory.csv", index=False)
    (out/"external_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    lines = ["# Frozen external curvature evaluation", "",
             f"Cohort: {manifest['cohort_id']}; participants: {metadata['participants']}; recordings: {len(records)}.",
             "Historical HABS operating points: fixed 0.293 mm, quantile 0.977, MAD multiplier 8.",
             "The v2 blink mask is corrected; the historical calibration was under v1.",
             "External independence is declared by the provider, not independently verified.",
             "No external multiplier selection or threshold-policy changes are performed.",
             "Quantile/MAD thresholds are computed within each input recording-eye as specified.",
             "Jump coverage is a proxy; synthetic pulses/spikes are not natural ground truth.",
             "", "| Method | Retention % | Jump coverage % | Spike detection % | Pulse loss % |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for r in summary.itertuples():
        lines.append(f"| {r.candidate} | {r.retention_pct:.3f} | {r.jump_coverage_pct:.3f} | "
                     f"{r.spike_detection_pct:.3f} | {r.pulse_rejection_pct:.4f} |")
    (out/"external_report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest_path", type=Path)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--n-jobs", type=int, default=3)
    print(run(**vars(parser.parse_args())))


if __name__ == "__main__":
    main()
