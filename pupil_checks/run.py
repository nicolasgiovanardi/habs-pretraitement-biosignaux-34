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
  coefs.csv        each person's own U correction (mm per SD of gaze); shared_* use the median of everyone else's
  artefact_timing.csv  per participant x action x second: share of the movement around the artefact marker
  errors.csv       participants that could not be processed
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .pupil_methods import ACTIONS, MARKED_S, METHODS, analyse_participant, corr, personal_coefs

COEF_NAMES = ["gx", "gx2", "gy", "gy2"]

METRICS = [("geometry_left", "lower"), ("lr_agreement", "higher"), ("noise", "lower"),
           ("data_kept", "higher"), ("onset_response", "higher")]


def _fit(pid, folder):
    try:
        return pid, personal_coefs(folder)
    except Exception:  # noqa: BLE001 - reported later by _one
        return pid, None


def shared_for(pid, coefs):
    """Correction for a person never seen: the median of everyone else's own correction."""
    others = [c for p, c in coefs.items() if p != pid and c is not None]
    if not others:
        return None
    return {side: np.median([c[side] for c in others], axis=0) for side in ("l", "r")}


def _one(pid, folder, labels, shared):
    try:
        return analyse_participant(pid, folder, labels, shared)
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


def shared_text(S, C):
    """Does a correction learned from other people do as well as the person's own?"""
    lines = ["NO TRAINING DAY: shared_* = median correction of everyone else, never fitted on this person"]
    g = S.pivot(index="participant", columns="method", values="geometry_left")
    for own, sh in [("ours_U", "shared_U"), ("ours_U_down", "shared_U_down")]:
        if sh not in g:
            continue
        d = g[[own, sh]].dropna()
        lines.append(f"  eye angle left, {sh} vs {own}: median {d[sh].median():.3f} vs {d[own].median():.3f}, "
                     f"shared is better for {int((d[sh] < d[own]).sum())}/{len(d)} people")
    if len(C):
        lines.append("  the correction itself, mm per SD of gaze, median [25%-75%] across people:")
        for side, name in [("l", "left eye"), ("r", "right eye")]:
            c = C[C.eye == side]
            lines.append(f"    {name:9s} " + "  ".join(
                f"{k} {c[k].median():+.3f} [{c[k].quantile(.25):+.3f} {c[k].quantile(.75):+.3f}]" for k in COEF_NAMES))
    return "\n".join(lines)


def timing_text(P, A):
    """Do the instructed eye and head movements happen inside the marked artefact windows?"""
    lines = [f"ARTEFACT WINDOWS: where the movement happens, in seconds after the start marker "
             f"(marked window = 0 to {MARKED_S} s)"]
    for name, _, _ in ACTIONS:
        if f"start_s_{name}" not in P or P[f"start_s_{name}"].notna().sum() == 0:
            continue
        ins, s, e = P[f"inside_pct_{name}"].dropna(), P[f"start_s_{name}"].dropna(), P[f"end_s_{name}"].dropna()
        a = A[(A.action == name) & (A.second >= 0)]
        blocks = (a.assign(block=a.second // MARKED_S).groupby(["participant", "block"]).share.sum() * 100).groupby("block").median()
        lines.append(f"  {name:10s} n={len(ins):3d}  inside the marked window: {ins.median():3.0f}% of the movement "
                     f"(under half for {int((ins < 50).sum())}/{len(ins)} people)")
        lines.append(f"  {'':10s} movement runs from {s.median():.0f} s [{s.quantile(.25):.0f}-{s.quantile(.75):.0f}] "
                     f"to {e.median():.0f} s [{e.quantile(.25):.0f}-{e.quantile(.75):.0f}]")
        lines.append(f"  {'':10s} share per {MARKED_S} s block: " + ", ".join(
            f"{int(b) * MARKED_S}-{int(b) * MARKED_S + MARKED_S} s {v:.0f}%" for b, v in blocks.items())
            + "  (25% each if spread evenly)")
    if len(lines) == 1:
        lines.append("  no artefact recordings with clear movements")
    return "\n".join(lines)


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

    # pass 1: each person's own correction; pass 2: all methods, shared_* using everyone else's
    coefs = dict(Parallel(n_jobs=n_jobs, batch_size=1, verbose=0)(delayed(_fit)(f.name, f) for f in folders))
    print(f"[pupil_checks] own correction fitted for {sum(c is not None for c in coefs.values())} participants "
          f"in {time.time() - t0:.0f} s", flush=True)
    results = Parallel(n_jobs=n_jobs, batch_size=1, verbose=0)(
        delayed(_one)(f.name, f, labels, shared_for(f.name, coefs)) for f in folders)

    rows, trials, extras, profiles = [], [], [], []
    for r, t, e in results:
        rows += r
        if len(t):
            trials.append(t)
        if "timing_profile" in e:
            profiles.append(e.pop("timing_profile"))
        extras.append(e)
    A = pd.concat(profiles, ignore_index=True) if profiles else pd.DataFrame(columns=["participant", "action", "second", "share"])
    S = pd.DataFrame(rows)
    T = pd.concat(trials, ignore_index=True) if trials else pd.DataFrame()
    P = pd.DataFrame(extras)
    P[P.status != "ok"].to_csv(out_dir / "errors.csv", index=False)
    if S.empty:
        raise RuntimeError("No participant could be processed; see errors.csv")

    summ, text, T = summarise(S, P, T)
    C = pd.DataFrame([dict(participant=p, eye=side, **dict(zip(COEF_NAMES, c[side])))
                      for p, c in coefs.items() if c is not None for side in ("l", "r")])
    C.to_csv(out_dir / "coefs.csv", index=False)
    text += "\n\n" + shared_text(S, C)
    A.to_csv(out_dir / "artefact_timing.csv", index=False)
    text += "\n\n" + timing_text(P, A)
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
