"""Combine completed HABS timing shards without losing their hardware provenance."""
import argparse
import json
from pathlib import Path

import pandas as pd

from src.experiments.efficiency import curvature_pairwise, summarize_real


def combine(shard_dirs, out_dir):
    shards = [Path(d) for d in shard_dirs]
    if not shards:
        raise ValueError("At least one benchmark shard is required")
    metadata = [json.loads((d / "runtime_metadata.json").read_text()) for d in shards]
    count = metadata[0]["shard_count"]
    if len(shards) != count or {m["shard_index"] for m in metadata} != set(range(count)):
        raise ValueError("Provide exactly one output directory for each shard")
    keys = ("config", "methods", "versions", "seed", "repeats", "warmups",
            "max_recordings", "include_pilot", "memory_tracing", "shard_count")
    if any(m[k] != metadata[0][k] for m in metadata for k in keys):
        raise ValueError("The shard protocols differ")
    methods = metadata[0]["methods"]
    trials, inventory = [], []
    for d, m in zip(shards, metadata, strict=True):
        frame = pd.read_csv(d / "runtime_trials.csv")
        skipped = pd.read_csv(d / "runtime_skipped.csv")["recording"]
        timed = frame["recording"].drop_duplicates()
        if (len(timed) != m["recordings"] or len(skipped) != m["missing_oculometry_skips"]
                or len(timed) + len(skipped) != m["assigned_recordings"]):
            raise ValueError(f"Recording counts disagree in {d}")
        expected_repeats = set(range(m["repeats"]))
        trial_keys = ["recording", "method", "repeat"]
        if (frame.duplicated(trial_keys).any()
                or any(set(g.method) != set(methods) for _, g in frame.groupby("recording"))
                or any(set(g.repeat) != expected_repeats
                       for _, g in frame.groupby(["recording", "method"]))):
            raise ValueError(f"Incomplete paired timing rounds in {d}")
        index = m["shard_index"]
        trials.append(frame.assign(shard_index=index, cpu_model=m["cpu_model"]))
        inventory.extend(dict(recording=recording, shard_index=index, status=status)
                         for names, status in ((timed, "timed"), (skipped, "missing_oculometry"))
                         for recording in names)
    inventory = pd.DataFrame(inventory)
    if inventory.recording.duplicated().any():
        raise ValueError("Recordings overlap between shards")
    trials = pd.concat(trials, ignore_index=True)
    summary, per_recording, speedups = summarize_real(trials, seed=metadata[0]["seed"], methods=methods)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    trials.to_csv(out / "runtime_trials.csv", index=False)
    inventory.to_csv(out / "runtime_inventory.csv", index=False)
    summary.to_csv(out / "runtime_summary.csv", index=False)
    per_recording.to_csv(out / "runtime_recordings.csv", index=False)
    speedups.to_csv(out / "runtime_participant_speedups.csv", index=False)
    curvature_pairwise(per_recording, seed=metadata[0]["seed"]).to_csv(
        out / "runtime_curvature_pairwise.csv", index=False)
    report = {
        "recordings": int(inventory.status.eq("timed").sum()),
        "missing_oculometry_skips": int(inventory.status.eq("missing_oculometry").sum()),
        "participants": int(trials.participant.nunique()),
        "cpu_models": sorted({m["cpu_model"] for m in metadata}),
        "interpretation": "Each recording-method comparison is paired on one host. "
                          "Absolute timings describe the realized mix of HABS machines.",
        "shards": sorted(metadata, key=lambda m: m["shard_index"]),
    }
    (out / "runtime_metadata.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("shards", nargs="+", type=Path)
    args = parser.parse_args()
    result = combine(args.shards, args.out_dir)
    print(f"Combined {result['recordings']} recordings from {result['participants']} participants")


if __name__ == "__main__":
    main()
