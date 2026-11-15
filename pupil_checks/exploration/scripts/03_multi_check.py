"""
Test the pupil ideas on MANY participants, not just P001.

What it does:
  1. Picks N participants (with labels) from participants_train.csv
  2. Downloads only what we need for each: day artefact + emotion-video recordings
     (about 0.5 GB per person; resting-state is skipped)
  3. Computes the same checks as check_pupil.py for every person
  4. Saves a table (multi_summary.csv) and plots (multi_plots.png) to ~/team_plots/

Run:   python multi_check.py            (10 participants)
       python multi_check.py 20         (20 participants)
Already-downloaded files are skipped, so re-running is cheap.
"""
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import mne
from pathlib import Path
from huggingface_hub import snapshot_download

mne.set_log_level("WARNING")
N = int(sys.argv[1]) if len(sys.argv) > 1 else 10
REPO = "HABSteam/multimodal-eeg-emotion"
D = Path.home() / "data"
OUT = Path.home() / "data_checks"
OUT.mkdir(exist_ok=True)
DS = 20  # 1000 Hz -> 50 Hz

L, R = "pupildiameter_le", "pupildiameter_ri"
GAZE = ["gaze_x", "gaze_y"]
AXIS = ["opticalaxisx_lef", "opticalaxisy_lef", "opticalaxisz_lef"]
POS = ["eyeballcenterx_l", "eyeballcentery_l", "eyeballcenterz_l"]
NEED = GAZE + [L, R] + AXIS + POS + ["GSR"]
BLOCKS = {"quiet rest": 10000, "eyes L/R": 10008, "eyes up/down": 10010, "turn head": 10012,
          "tilt head": 10014, "jaw clench": 10016, "swallow": 10018}


# ---------------- helpers ----------------
def load(path):
    raw = mne.io.read_raw_bdf(path, preload=False)
    chs = [c for c in NEED if c in raw.ch_names]
    X = raw.get_data(picks=chs)[:, ::DS]
    df = pd.DataFrame(X.T, columns=chs)
    df["t"] = np.arange(len(df)) * DS / raw.info["sfreq"]
    ann = []
    for t, d in zip(raw.annotations.onset, raw.annotations.description):
        try:
            ann.append((float(t), int(float(d))))
        except ValueError:
            pass
    return df, ann


def valid(p):
    med = np.nanmedian(p)
    return np.isfinite(p) & (p > 0.6 * med) & (p < 1.6 * med)


def clean(p):
    p = np.asarray(p, dtype=float).copy()
    p[~valid(p)] = np.nan
    return p


def r2(y, X):
    m = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    if m.sum() < 20:
        return np.nan
    A = np.column_stack([X[m], np.ones(m.sum())])
    coef, *_ = np.linalg.lstsq(A, y[m], rcond=None)
    return 1 - (y[m] - A @ coef).var() / y[m].var()


def corr(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b)
    return np.corrcoef(a[m], b[m])[0, 1] if m.sum() > 5 else np.nan


def span(ann, code):
    t0 = next((t for t, c in ann if c == code), None)
    if t0 is None:
        return None
    t1 = next((t for t, c in ann if c == code + 1 and t > t0), None)
    return (t0, t1) if t1 else None


# ---------------- pick participants ----------------
parts = pd.read_csv(D / "participants_train.csv", na_values=["TESTSUBJECT"]).dropna(subset=["age"])
ids = parts.participant_id.tolist()
rng = np.random.default_rng(0)
chosen = ["P001"] + [p for p in rng.permutation(ids) if p != "P001"][: N - 1]
print("Participants:", chosen)

labels = pd.read_csv(D / "labels_train.csv", na_values=["TESTSUBJECT"])
labels["day"] = labels["day"].astype("Int64")

summary, trials = [], []
for pid in chosen:
    print(f"\n=== {pid} ===")
    try:
        snapshot_download(REPO, repo_type="dataset", local_dir=str(D),
                          allow_patterns=[f"PREPROCESSED/{pid}/*artefact*",
                                          f"PREPROCESSED/{pid}/*emotion-video*",
                                          f"PREPROCESSED/{pid}/*metadata*"])
    except Exception as e:
        print("  download failed:", e)
        continue
    P = D / "PREPROCESSED" / pid
    bdfs = sorted(P.glob("*.bdf")) if P.exists() else []
    if not bdfs:
        print("  no recordings, skipped")
        continue
    row = {"participant": pid}
    vids = [f for f in bdfs if "emotion-video" in f.name]
    arts = [f for f in bdfs if "artefact" in f.name]

    # --- video: availability, trend, left vs right, trials ---
    vv, slopes, lr_lvl, lr_chg, gaps = [], [], [], [], []
    lab = labels[labels.participant_id == pid]
    for f in vids:
        try:
            df, ann = load(f)
        except Exception as e:
            print("  could not read", f.name, e)
            continue
        if L not in df or R not in df:
            continue
        both = valid(df[L].to_numpy()) & valid(df[R].to_numpy())
        vv.append(both.mean() * 100)
        pm = pd.Series(both).groupby((df.t // 60).astype(int)).mean() * 100
        if len(pm) > 2:
            slopes.append(np.polyfit(pm.index, pm.values, 1)[0])
        l, r = clean(df[L]), clean(df[R])
        lr_lvl.append(corr(l, r))
        lr_chg.append(corr(pd.Series(l).diff(10), pd.Series(r).diff(10)))
        m = np.isfinite(l) & np.isfinite(r)
        gaps.append(np.mean(np.abs(l[m] - r[m]) > 0.4) * 100)
        day = int(f.name.split("_")[1].split("-")[1])
        ld = lab[lab.day == day].drop_duplicates("start_marker").set_index("start_marker")
        for i, (t0, code) in enumerate(ann):
            if code not in ld.index:
                continue
            t1 = next((t for t, c in ann[i + 1:] if c == code + 1), None)
            if t1 is None:
                continue
            pre, dur = df[(df.t >= t0 - 1) & (df.t < t0)], df[(df.t >= t0) & (df.t <= t1)]
            if len(pre) < 10 or len(dur) < 10:
                continue
            trials.append(dict(participant=pid,
                               pupil=np.nanmean(clean(dur[L])) - np.nanmean(clean(pre[L])),
                               gsr=(dur["GSR"].mean() - pre["GSR"].mean()) if "GSR" in df else np.nan,
                               arousal=ld.loc[code, "rating_arousal"]))
    row.update(valid_video_pct=np.nanmean(vv) if vv else np.nan,
               trend_pct_per_min=np.nanmean(slopes) if slopes else np.nan,
               lr_level_r=np.nanmean(lr_lvl) if lr_lvl else np.nan,
               lr_change_r=np.nanmean(lr_chg) if lr_chg else np.nan,
               lr_gap_over_04_pct=np.nanmean(gaps) if gaps else np.nan)

    # --- artefact: geometry dependence per block ---
    if arts:
        try:
            adf, aann = load(arts[0])
            for name, code in BLOCKS.items():
                sp = span(aann, code)
                if not sp:
                    continue
                b = adf[(adf.t >= sp[0]) & (adf.t <= sp[1])]
                p = clean(b[L])
                row[f"R2gaze_{name}"] = r2(p, b[[c for c in GAZE if c in b]].to_numpy())
                row[f"R2pos_{name}"] = r2(p, b[[c for c in POS if c in b]].to_numpy())
        except Exception as e:
            print("  artefact failed:", e)

    pt = pd.DataFrame([t for t in trials if t["participant"] == pid])
    if len(pt) > 5:
        row.update(r_pupil_gsr=corr(pt.pupil, pt.gsr), r_pupil_arousal=corr(pt.pupil, pt.arousal),
                   r_gsr_arousal=corr(pt.gsr, pt.arousal), n_trials=len(pt))
    summary.append(row)
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()})

S = pd.DataFrame(summary)
S.to_csv(OUT / "multi_summary.csv", index=False)
T = pd.DataFrame(trials)

# ---------------- printed summary ----------------
print("\n" + "=" * 70 + f"\nSUMMARY OVER {len(S)} PARTICIPANTS (median [25%-75%])\n" + "=" * 70)
for c in [c for c in S.columns if c != "participant"]:
    v = S[c].dropna()
    if len(v):
        print(f"  {c:28s} {v.median():8.3f}  [{v.quantile(.25):.3f} - {v.quantile(.75):.3f}]  n={len(v)}")
if {"R2gaze_quiet rest", "R2gaze_eyes L/R"} <= set(S.columns):
    m = S[["R2gaze_quiet rest", "R2gaze_eyes L/R"]].dropna()
    print(f"\n  Eye angle effect: R2 higher in eyes L/R than quiet rest for "
          f"{(m['R2gaze_eyes L/R'] > m['R2gaze_quiet rest']).sum()}/{len(m)} people")
if {"R2gaze_swallow", "R2gaze_jaw clench"} <= set(S.columns):
    m = S[["R2gaze_swallow", "R2gaze_jaw clench"]].dropna()
    print(f"  Jaw vs swallow: jaw R2 higher than swallow for "
          f"{(m['R2gaze_jaw clench'] > m['R2gaze_swallow']).sum()}/{len(m)} people")
if len(T):
    Tz = T.copy()
    for c in ["pupil", "gsr", "arousal"]:
        Tz[c] = Tz.groupby("participant")[c].transform(lambda x: (x - x.mean()) / x.std())
    print(f"  Pooled (within-person z-scored, {len(Tz)} videos): "
          f"pupil-GSR r={corr(Tz.pupil, Tz.gsr):+.2f}, pupil-arousal r={corr(Tz.pupil, Tz.arousal):+.2f}, "
          f"GSR-arousal r={corr(Tz.gsr, Tz.arousal):+.2f}")

# ---------------- plots ----------------
fig, ax = plt.subplots(2, 3, figsize=(20, 11))

# a. eye angle effect, paired per person
cols = [c for c in ["R2gaze_quiet rest", "R2gaze_eyes L/R", "R2gaze_eyes up/down"] if c in S]
if cols:
    for _, rw in S[cols].iterrows():
        ax[0, 0].plot(range(len(cols)), rw.values, "o-", color="gray", alpha=0.5)
    ax[0, 0].plot(range(len(cols)), S[cols].median().values, "o-", color="red", lw=3, label="median")
    ax[0, 0].set_xticks(range(len(cols)))
    ax[0, 0].set_xticklabels([c.replace("R2gaze_", "") for c in cols])
    ax[0, 0].set_ylabel("R² of pupil on gaze")
    ax[0, 0].set_title("Idea 1: eye angle changes pupil size\n(each grey line = one person)")
    ax[0, 0].legend()

# b. all artefact blocks
bcols = [f"R2gaze_{b}" for b in BLOCKS if f"R2gaze_{b}" in S]
if bcols:
    ax[0, 1].boxplot([S[c].dropna() for c in bcols], tick_labels=[c.replace("R2gaze_", "") for c in bcols])
    for i, c in enumerate(bcols):
        ax[0, 1].scatter(np.full(S[c].notna().sum(), i + 1), S[c].dropna(), s=12, alpha=0.6)
    ax[0, 1].tick_params(axis="x", rotation=25)
    ax[0, 1].set_ylabel("R² of pupil on gaze")
    ax[0, 1].set_title("Geometry effect per artefact block\n(swallow should be low = clean 'nothing changes' test)")

# c. left vs right
lr = [c for c in ["lr_level_r", "lr_change_r"] if c in S]
if lr:
    ax[0, 2].boxplot([S[c].dropna() for c in lr], tick_labels=["size (level)", "moment-to-moment change"])
    for i, c in enumerate(lr):
        ax[0, 2].scatter(np.full(S[c].notna().sum(), i + 1), S[c].dropna(), s=15)
    ax[0, 2].set_ylabel("left–right correlation r")
    ax[0, 2].set_title("Idea 2: eyes agree on size but not always on changes\n(gap = one-eye errors to catch)")

# d. data availability + trend
if "valid_video_pct" in S:
    ax[1, 0].bar(S.participant, S.valid_video_pct)
    ax[1, 0].axhline(80, color="r", ls="--", label="80% (papers drop below)")
    ax[1, 0].set_ylim(0, 105)
    ax[1, 0].tick_params(axis="x", rotation=60)
    ax[1, 0].set_ylabel("% valid pupil (video)")
    tr = S.trend_pct_per_min.dropna()
    ax[1, 0].set_title(f"Data availability per person\nquality trend: {(tr < 0).sum()}/{len(tr)} people get worse over the session")
    ax[1, 0].legend()

# e. per-person correlations
rc = [c for c in ["r_pupil_gsr", "r_pupil_arousal", "r_gsr_arousal"] if c in S]
if rc:
    ax[1, 1].boxplot([S[c].dropna() for c in rc], tick_labels=["pupil–GSR", "pupil–arousal", "GSR–arousal"])
    for i, c in enumerate(rc):
        ax[1, 1].scatter(np.full(S[c].notna().sum(), i + 1), S[c].dropna(), s=15)
    ax[1, 1].axhline(0, color="k", lw=0.8)
    ax[1, 1].axhline(0.65, color="g", ls="--", label="best paper (after brightness removal)")
    ax[1, 1].set_ylabel("r per person")
    ax[1, 1].set_title("Raw data: per-person links between pupil, GSR, arousal")
    ax[1, 1].legend()

# f. pooled
if len(T):
    ax[1, 2].scatter(Tz.arousal + np.random.uniform(-0.15, 0.15, len(Tz)), Tz.pupil, s=6, alpha=0.4)
    ax[1, 2].set_xlabel("arousal rating (z within person)")
    ax[1, 2].set_ylabel("pupil change (z within person)")
    ax[1, 2].set_title(f"All videos pooled ({len(Tz)}): pupil vs arousal r = {corr(Tz.arousal, Tz.pupil):+.2f}")

fig.suptitle(f"Pupil ideas tested on {len(S)} participants (raw PREPROCESSED data, before our cleaning)",
             fontsize=15, fontweight="bold")
fig.tight_layout()
fig.savefig(OUT / "multi_plots.png", dpi=120)
print(f"\nSaved: {OUT/'multi_summary.csv'} and {OUT/'multi_plots.png'}")
