"""Explore residual gaze association after CLEAR and an optional correction.

    python -m src.experiments.gaze_residual /data out/gaze_residual --n-jobs 8

Writes gaze_residual.csv (one row per recording and eye), summary.csv,
summary.txt and errors.csv. No signals are saved.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from src.experiments.gaze_residual.correction import evaluate
from src.pupillometry.clear import clean_pupil
from src.pupillometry.config import CLEAR_METHOD

METRICS = [("gaze_r2", "lower"), ("gaze_r2_raw", "lower"),
           ("roughness", "context"), ("lr_r", "context")]


def one_recording(path):
    from src.pupillometry.loader import load_pupil_recording
    try:
        rec = load_pupil_recording(path)
        samples = rec.samples
        if not {"gaze_x", "gaze_y"} <= set(samples):
            raise ValueError("no gaze channels")
        cleaned = clean_pupil(samples, CLEAR_METHOD)
        rate = float(rec.info["reconstructed_rate_hz"])
        rows = evaluate(cleaned, rate)
        for row in rows:
            name = f"pupildiameter_{row['eye']}"
            observed = np.isfinite(samples[name].to_numpy(float))
            kept = observed & np.isfinite(cleaned[name].to_numpy(float))
            row.update(participant=rec.participant, recording=path.stem, day=rec.day,
                       clear_retained_pct=100 * kept.sum() / max(observed.sum(), 1))
        return rows, None
    except Exception as err:  # one bad recording must not stop the run
        return [], dict(recording=Path(path).stem, error=f"{type(err).__name__}: {err}"[:300])


def summarise(df):
    """Pair defined outcomes, average recording-eyes within participant, then summarize."""
    lines = [f"GAZE ASSOCIATION AFTER CLEAR - {df.participant.nunique()} participants, "
             f"{df.recording.nunique()} recordings, {len(df)} recording-eyes",
             "Exploratory: fit the correction on the first half, score original "
             "and corrected native-grid values on the second half.",
             "Participant is the aggregation unit. R-squared describes "
             "association, not artifact accuracy.", ""]
    rows = []
    for name, direction in METRICS:
        columns = [f"{name}_clear", f"{name}_corrected"]
        pairs = df[["participant", *columns]].replace([np.inf, -np.inf], np.nan)
        pairs = pairs.dropna(subset=columns).groupby("participant")[columns].mean()
        a, b = (pairs[c] for c in columns)
        wins = int((b < a).sum()) if direction == "lower" else None
        rows.append(dict(metric=name, direction=direction,
                         clear_median=a.median(), corrected_median=b.median(),
                         median_paired_change=(b - a).median(),
                         corrected_wins=wins, n_participants=len(pairs)))
        lines.append(f"{name:14s} CLEAR {a.median():.4f}  CLEAR+gaze {b.median():.4f} "
                     f"({len(pairs)} paired participants)")
    extras = df.groupby("participant")[["variance_reduction_pct", "clear_retained_pct"]].mean()
    change = extras.variance_reduction_pct.dropna()
    lines += ["", f"Actual raw variance reduction: participant median {change.median():.1f}% "
              f"[{change.quantile(.25):.1f}, {change.quantile(.75):.1f}]",
              f"CLEAR retained {extras.clear_retained_pct.median():.2f}% of observed samples; "
              "the correction does not change the finite-sample mask.",
              "Variance reduction, roughness and binocular correlation do not identify "
              "physiological preservation."]
    return pd.DataFrame(rows), "\n".join(lines)


def run(data_dir, out_dir, *, layer="CURATED", task="emotion-video", max_recordings=None, n_jobs=8):
    from src.pupillometry.loader import discover_recordings
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [p for p in discover_recordings(data_dir, layer) if f"_task-{task}_" in p.name]
    paths = paths[:max_recordings] if max_recordings else paths
    print(f"[gaze_residual] {len(paths)} {task} recordings in {layer}", flush=True)
    results = Parallel(n_jobs=n_jobs, batch_size=1)(delayed(one_recording)(p) for p in paths)
    rows = [r for rs, _ in results for r in rs]
    errors = pd.DataFrame([e for _, e in results if e])
    errors.to_csv(out_dir / "errors.csv", index=False)
    if not rows:
        raise RuntimeError("No recording could be evaluated; see errors.csv")
    df = pd.DataFrame(rows)
    summary, text = summarise(df)
    df.to_csv(out_dir / "gaze_residual.csv", index=False)
    summary.to_csv(out_dir / "summary.csv", index=False)
    (out_dir / "summary.txt").write_text(text + "\n")
    (out_dir / "run_metadata.json").write_text(json.dumps(dict(
        layer=layer, task=task, recordings=len(paths), evaluated=int(df.recording.nunique()),
        errors=len(errors), method=CLEAR_METHOD,
        correction_protocol="native-grid-split-linear-detrend-v2",
        aggregation="mean of paired recording-eyes within participant; median across participants",
        conditional_on_full_recording_clear=True), indent=2))
    for line in text.splitlines():
        print(line, flush=True)
    print(f"[gaze_residual] errors: {len(errors)}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("data_dir", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--layer", default="CURATED")
    ap.add_argument("--task", default="emotion-video")
    ap.add_argument("--max-recordings", type=int)
    ap.add_argument("--n-jobs", type=int, default=8)
    a = ap.parse_args()
    run(a.data_dir, a.out_dir, layer=a.layer, task=a.task,
        max_recordings=a.max_recordings, n_jobs=a.n_jobs)
