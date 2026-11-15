"""
Run the pupil cleaning comparison on every participant and write summary tables.

    from pupil_checks.run import run_all
    run_all(data_dir, out_dir)                 # all participants
    run_all(data_dir, out_dir, max_participants=5)   # smoke test

Locally:  python -m pupil_checks.run --data-dir ./sample --out-dir ./out/pupil_checks

Outputs (CSV only, no recordings):
  per_method.csv   one row per participant x method (held-out metrics)
  per_person.csv   per-participant checks (availability, left-right, body ruler, timing, looking down)
  trials.csv       per held-out video: pupil change, GSR change, arousal, per method
  summary.csv      median per method + how many people beat 'standard' + pooled arousal/GSR r
  summary.txt      the same in readable form, plus the per-person checks
  errors.csv       participants that could not be processed
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .pupil_methods import METHODS, analyse_participant, corr

METRICS = [("geometry_left", "lower"), ("lr_agreement", "higher"), ("noise", "lower"),
           ("data_kept", "higher"), ("onset_response", "higher")]


def _one(pid, folder, labels):
    try:
        return analyse_participant(pid, folder, labels)
    except Exception as e:  # noqa: BLE001 - one bad recording must not stop the run
        return [], pd.DataFrame(), {"participant": pid, "status": "error", "error": f"{type(e).__name__}: {e}"[:300]}


def _pooled(T, col_resp="resp"):
    out = {}
    for m in METHODS:
        tm = T[T.method == m].copy()
        if tm.empty:
            out[m] = (np.nan, np.nan, 0)
            continue
        for c in [col_resp, "gsr", "arousal"]:
            tm[c] = tm.groupby("participant")[c].transform(lambda x: (x - x.mean()) / x.std())
        out[m] = (corr(tm[col_resp], tm.arousal), corr(tm[col_resp], tm.gsr), len(tm))
    return out


def _crowd(T):
    """Brightness via the crowd: subtract the average response of OTHER people to the same video."""
    T = T.copy()
    if "video" not in T or T["video"].isna().all():
        T["resp_crowd"] = np.nan
        return T
    g = T.groupby(["method", "video"])["resp"]
    s, n = g.transform("sum"), g.transform("count")
    loo = (s - T["resp"]) / (n - 1)
    T["resp_crowd"] = np.where(n > 1, T["resp"] - loo, np.nan)
    return T


def summarise(S, P, T):
    lines, rows = [], []
    n = S.participant.nunique()
    base = S[S.method == "standard"].set_index("participant")
    T = _crowd(T) if len(T) else T
    pooled = _pooled(T) if len(T) else {m: (np.nan, np.nan, 0) for m in METHODS}
    pooled_c = _pooled(T, "resp_crowd") if len(T) else {m: (np.nan, np.nan, 0) for m in METHODS}
    for m in METHODS:
        sm = S[S.method == m].set_index("participant")
        row = {"method": m, "n_people": int(sm.index.nunique())}
        for k, d in METRICS:
            row[k] = sm[k].median()
            if m != "standard":
                common = sm.index.intersection(base.index)
                a, b = sm.loc[common, k], base.loc[common, k]
                ok = a.notna() & b.notna()
                row[f"{k}_beats_standard"] = int(((a < b) if d == "lower" else (a > b))[ok].sum())
                row[f"{k}_n"] = int(ok.sum())
        row["arousal_r"], row["gsr_r"], row["n_videos"] = pooled[m]
        row["arousal_r_after_crowd_brightness"] = pooled_c[m][0]
        rows.append(row)
    summ = pd.DataFrame(rows)

    lines.append(f"PUPIL CLEANING COMPARISON - {n} participants, held-out data (day1->day2 or half->half)")
    lines.append("=" * 110)
    lines.append(f"{'method':13s}" + "".join(f"{k:>22s}" for k, _ in METRICS) + f"{'arousal_r':>11s}{'crowd_ar_r':>12s}{'gsr_r':>8s}")
    for _, r in summ.iterrows():
        s = f"{r['method']:13s}"
        for k, _ in METRICS:
            beat = f" ({int(r[f'{k}_beats_standard'])}/{int(r[f'{k}_n'])})" if r["method"] != "standard" else ""
            s += f"{r[k]:>12.3f}{beat:>10s}"
        s += f"{r['arousal_r']:>+11.3f}{r['arousal_r_after_crowd_brightness']:>+12.3f}{r['gsr_r']:>+8.3f}"
        lines.append(s)
    lines.append("(k/n) = people where the method beats 'standard'. lower is better for geometry_left and noise.")
    lines.append("arousal_r / gsr_r pooled over held-out videos, z-scored within person.")
    lines.append("crowd_ar_r = arousal_r after subtracting other people's average response to the same video (brightness).")

    ok = P[P.status == "ok"] if "status" in P else P
    lines.append("")
    lines.append("PER-PERSON CHECKS (median [25%-75%])")
    for c in ["valid_video_pct", "lr_level_r", "lr_gap_over_04_pct", "eye_distance_mm", "ruler_gap_ratio",
              "looking_down_pct", "flag_ruler_pct", "flag_one_eye_pct", "peak_s_eyes_LR", "peak_s_eyes_UD"]:
        if c in ok and ok[c].notna().any():
            v = ok[c].dropna()
            lines.append(f"  {c:22s} {v.median():8.3f}  [{v.quantile(.25):.3f} - {v.quantile(.75):.3f}]  n={len(v)}")
    for c in ["later_than_label_eyes_LR", "later_than_label_eyes_UD"]:
        if c in ok and ok[c].notna().any():
            v = ok[c].dropna().astype(bool)
            lines.append(f"  {c:22s} {int(v.sum())}/{len(v)} people move later than the marked window")
    if "ruler_gap_ratio" in ok:
        v = ok.ruler_gap_ratio.dropna()
        lines.append(f"  body ruler: left-right gap larger when eye distance is off for {int((v > 1).sum())}/{len(v)} people")
    if "lr_level_r" in ok:
        worst = ok.nsmallest(5, "lr_level_r")[["participant", "lr_level_r", "lr_gap_over_04_pct"]]
        lines.append("  5 worst left-right agreement (likely bad recordings):")
        for _, r in worst.iterrows():
            lines.append(f"    {r.participant}: r={r.lr_level_r:.2f}, gap>0.4mm {r.lr_gap_over_04_pct:.1f}%")
    return summ, "\n".join(lines), T


def run_all(data_dir, out_dir, max_participants=None, n_jobs=-1, layer="PREPROCESSED"):
    t0 = time.time()
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    labels = pd.read_csv(data_dir / "labels_train.csv", na_values=["TESTSUBJECT"])
    labels["day"] = pd.to_numeric(labels["day"], errors="coerce").astype("Int64")
    folders = sorted(p for p in (data_dir / layer).glob("P*") if p.is_dir())
    if max_participants:
        folders = folders[:max_participants]
    print(f"[pupil_checks] {len(folders)} participants in {data_dir / layer}", flush=True)

    results = Parallel(n_jobs=n_jobs, batch_size=1, verbose=0)(
        delayed(_one)(f.name, f, labels) for f in folders)

    rows, trials, extras = [], [], []
    for r, t, e in results:
        rows += r
        if len(t):
            trials.append(t)
        extras.append(e)
    S = pd.DataFrame(rows)
    T = pd.concat(trials, ignore_index=True) if trials else pd.DataFrame()
    P = pd.DataFrame(extras)
    P[P.status != "ok"].to_csv(out_dir / "errors.csv", index=False)
    if S.empty:
        raise RuntimeError("No participant could be processed; see errors.csv")

    summ, text, T = summarise(S, P, T)
    S.to_csv(out_dir / "per_method.csv", index=False)
    P.to_csv(out_dir / "per_person.csv", index=False)
    T.to_csv(out_dir / "trials.csv", index=False)
    summ.to_csv(out_dir / "summary.csv", index=False)
    (out_dir / "summary.txt").write_text(text + "\n")
    (out_dir / "run_metadata.json").write_text(json.dumps(
        {"layer": layer, "participants": len(folders), "processed": int(S.participant.nunique()),
         "errors": int((P.status != "ok").sum()), "methods": METHODS, "seconds": round(time.time() - t0)}, indent=2))
    for line in text.splitlines():
        print(line, flush=True)
    print(f"[pupil_checks] done in {time.time() - t0:.0f} s -> {out_dir}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("out/pupil_checks"))
    ap.add_argument("--max-participants", type=int)
    ap.add_argument("--n-jobs", type=int, default=-1)
    a = ap.parse_args()
    run_all(a.data_dir, a.out_dir, a.max_participants, a.n_jobs)
