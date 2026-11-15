"""
Feasibility check for the pupil-geometry project on participant P001.

Answers, with numbers:
  0. What eye data exists (no images - only numbers per eye)?
  1. How much pupil data is valid, and does it get worse over the session?
  2. Do left and right pupils agree?
  3. Does pupil size change with eye angle (artefact eye-movement blocks)?
  4. Does pupil size change with head distance (artefact head blocks)?
  5. Does the pupil stay still when nothing should change (jaw / swallow)?
  6. Does the pupil response to videos match GSR and arousal ratings?

Run:  python ~/check_pupil.py
Output: printed report + ~/check_pupil.png
"""
import mne
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

mne.set_log_level("WARNING")
D = Path.home() / "data"
P = D / "PREPROCESSED" / "P001"
DS = 20  # keep every 20th sample: 1000 Hz -> 50 Hz (enough for pupil, GSR)

EYE = ["gaze_x", "gaze_y", "pupildiameter_le", "pupildiameter_ri",
       "eyeballcenterx_l", "eyeballcentery_l", "eyeballcenterz_l",
       "opticalaxisx_lef", "opticalaxisy_lef", "opticalaxisz_lef",
       "eyeballcenterx_r", "eyeballcentery_r", "eyeballcenterz_r",
       "opticalaxisx_rig", "opticalaxisy_rig", "opticalaxisz_rig"]
L, R = "pupildiameter_le", "pupildiameter_ri"


def load(name):
    raw = mne.io.read_raw_bdf(P / name, preload=False)
    sf = raw.info["sfreq"]
    chs = [c for c in EYE + ["GSR"] if c in raw.ch_names]
    X = raw.get_data(picks=chs)[:, ::DS]
    df = pd.DataFrame(X.T, columns=chs)
    df["t"] = np.arange(len(df)) * DS / sf
    ann = []
    for t, d in zip(raw.annotations.onset, raw.annotations.description):
        try:
            ann.append((float(t), int(float(d))))
        except ValueError:
            pass
    return raw, df, ann


def valid(p):
    med = np.nanmedian(p)
    return np.isfinite(p) & (p > 0.6 * med) & (p < 1.6 * med)


def r2(y, X):
    m = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    if m.sum() < 20:
        return np.nan
    A = np.column_stack([X[m], np.ones(m.sum())])
    coef, *_ = np.linalg.lstsq(A, y[m], rcond=None)
    res = y[m] - A @ coef
    return 1 - res.var() / y[m].var()


def block(df, ann, code):
    t0 = next((t for t, c in ann if c == code), None)
    t1 = next((t for t, c in ann if c == code + 1 and t0 is not None and t > t0), None)
    if t0 is None or t1 is None:
        return None
    return df[(df.t >= t0) & (df.t <= t1)]


def pupil_clean(b, col=L):
    p = b[col].to_numpy().copy()
    p[~valid(p)] = np.nan
    return p


def line(title):
    print("\n" + "=" * 70 + f"\n{title}\n" + "=" * 70)


files = sorted(p.name for p in P.glob("*.bdf"))
data = {f: load(f) for f in files}
fig, ax = plt.subplots(2, 3, figsize=(18, 10))

# ---------- 0. What exists ----------
line("0. WHAT EYE DATA EXISTS")
raw0, df0, _ = data[[f for f in files if "emotion-video" in f][0]]
eye_chs = [c for c in raw0.ch_names if c in EYE]
print(f"Eye channels found ({len(eye_chs)}): {eye_chs}")
print("No eye-camera images or video are stored - only numbers per eye per moment.")
for c in eye_chs:
    v = df0[c].to_numpy()
    print(f"  {c:20s} 5%={np.nanpercentile(v,5):9.3f}  median={np.nanmedian(v):9.3f}  95%={np.nanpercentile(v,95):9.3f}")
for side, cols in [("left", ["opticalaxisx_lef", "opticalaxisy_lef", "opticalaxisz_lef"]),
                   ("right", ["opticalaxisx_rig", "opticalaxisy_rig", "opticalaxisz_rig"])]:
    if all(c in df0 for c in cols):
        n = np.linalg.norm(df0[cols].to_numpy(), axis=1)
        print(f"  optical axis {side}: median length = {np.nanmedian(n):.3f}  (about 1.0 means it is a direction vector)")

# ---------- 1. Data availability ----------
line("1. DATA AVAILABILITY (% valid pupil samples)")
for f, (raw, df, ann) in data.items():
    vl, vr = valid(df[L].to_numpy()), valid(df[R].to_numpy())
    print(f"  {f:50s} left {vl.mean():5.1%}  right {vr.mean():5.1%}  both {(vl & vr).mean():5.1%}")
for f, (raw, df, ann) in data.items():
    if "emotion-video" in f:
        mins = (df.t // 60).astype(int)
        per_min = pd.Series(valid(df[L].to_numpy()) & valid(df[R].to_numpy())).groupby(mins).mean()
        ax[0, 0].plot(per_min.index, per_min.values * 100, marker="o", label=f.split("_")[1])
        slope = np.polyfit(per_min.index, per_min.values * 100, 1)[0] if len(per_min) > 2 else np.nan
        print(f"  {f.split('_')[1]} video: change in valid % per minute = {slope:+.2f} (negative = gets worse over time)")
ax[0, 0].set_title("1. Valid pupil data per minute (video)")
ax[0, 0].set_xlabel("minute")
ax[0, 0].set_ylabel("% valid (both eyes)")
ax[0, 0].legend()

# ---------- 2. Left vs right ----------
line("2. LEFT vs RIGHT PUPIL AGREEMENT (video sessions)")
for f, (raw, df, ann) in data.items():
    if "emotion-video" in f:
        l, r = df[L].to_numpy(), df[R].to_numpy()
        m = valid(l) & valid(r)
        corr = np.corrcoef(l[m], r[m])[0, 1]
        diff = np.abs(l[m] - r[m])
        dl, dr = np.diff(l), np.diff(r)
        md = m[1:] & m[:-1]
        dcorr = np.corrcoef(dl[md], dr[md])[0, 1]
        print(f"  {f.split('_')[1]}: level correlation r={corr:.2f}, change correlation r={dcorr:.2f}, "
              f"median |L-R|={np.median(diff):.3f}, samples with |L-R|>0.4: {np.mean(diff > 0.4):.1%}")
        idx = np.where(m)[0][::25]
        ax[0, 1].scatter(l[idx], r[idx], s=2, alpha=0.3, label=f.split("_")[1])
ax[0, 1].set_title("2. Left vs right pupil")
ax[0, 1].set_xlabel("left")
ax[0, 1].set_ylabel("right")
ax[0, 1].legend()

# ---------- 3-5. Artefact blocks ----------
art = [f for f in files if "artefact" in f]
if art:
    raw, df, ann = data[art[0]]
    geo_gaze = ["gaze_x", "gaze_y"]
    geo_axis = ["opticalaxisx_lef", "opticalaxisy_lef", "opticalaxisz_lef"]
    geo_dist = ["eyeballcenterx_l", "eyeballcentery_l", "eyeballcenterz_l"]
    blocks = {"quiet rest (eyes open)": 10000, "eyes left/right": 10008, "eyes up/down": 10010,
              "turn head": 10012, "tilt head": 10014, "jaw clench": 10016, "swallow": 10018}

    line("3-5. ARTEFACT BLOCKS: how much does left pupil depend on geometry?")
    print("  R2 = share of pupil variation explained (0 = none, 1 = all). Higher in movement blocks = geometry effect exists.")
    print(f"  {'block':24s} {'pupil SD':>9s} {'R2 gaze':>8s} {'R2 axis':>8s} {'R2 eyeball pos':>15s}")
    for name, code in blocks.items():
        b = block(df, ann, code)
        if b is None or len(b) < 50:
            print(f"  {name:24s} (not found)")
            continue
        p = pupil_clean(b)
        g = [c for c in geo_gaze if c in b]
        a = [c for c in geo_axis if c in b]
        e = [c for c in geo_dist if c in b]
        print(f"  {name:24s} {np.nanstd(p):9.3f} "
              f"{r2(p, b[g].to_numpy()) if g else np.nan:8.2f} "
              f"{r2(p, b[a].to_numpy()) if a else np.nan:8.2f} "
              f"{r2(p, b[e].to_numpy()) if e else np.nan:15.2f}")
        if code in (10008, 10010) and "gaze_x" in b:
            ax[0, 2].scatter(b["gaze_x"] if code == 10008 else b["gaze_y"], p, s=4, alpha=0.5,
                             label=name)
        if code in (10012, 10014) and "eyeballcenterz_l" in b:
            ax[1, 0].scatter(b["eyeballcenterz_l"], p, s=4, alpha=0.5, label=name)
    ax[0, 2].set_title("3. Pupil vs gaze during eye-movement blocks")
    ax[0, 2].set_xlabel("gaze x (left/right) or gaze y (up/down)")
    ax[0, 2].set_ylabel("left pupil")
    ax[0, 2].legend()
    ax[1, 0].set_title("4. Pupil vs eyeball distance (z) during head blocks")
    ax[1, 0].set_xlabel("eyeball centre z")
    ax[1, 0].set_ylabel("left pupil")
    ax[1, 0].legend()

# ---------- 6. Video trials: pupil vs GSR vs arousal ----------
line("6. VIDEO TRIALS: pupil response vs GSR response vs arousal rating")
labels = pd.read_csv(D / "labels_train.csv", na_values=["TESTSUBJECT"])
lab = labels[labels.participant_id == "P001"]
rows = []
for f, (raw, df, ann) in data.items():
    if "emotion-video" not in f:
        continue
    day = int(f.split("_")[1].split("-")[1])
    ld = lab[lab.day == day].set_index("start_marker")
    for i, (t0, code) in enumerate(ann):
        if code not in ld.index:
            continue
        t1 = next((t for t, c in ann[i + 1:] if c == code + 1), None)
        if t1 is None:
            continue
        pre = df[(df.t >= t0 - 1) & (df.t < t0)]
        dur = df[(df.t >= t0) & (df.t <= t1)]
        if len(pre) < 10 or len(dur) < 10:
            continue
        pp, pd_ = pupil_clean(pre), pupil_clean(dur)
        info = ld.loc[code]
        if isinstance(info, pd.DataFrame):
            info = info.iloc[0]
        rows.append(dict(day=day, code=code,
                         pupil_change=np.nanmean(pd_) - np.nanmean(pp),
                         gsr_change=dur["GSR"].mean() - pre["GSR"].mean() if "GSR" in df else np.nan,
                         arousal=info.get("rating_arousal", np.nan),
                         valence=info.get("rating_valence", np.nan)))
tr = pd.DataFrame(rows).dropna(subset=["pupil_change"])
print(f"  trials analysed: {len(tr)}")
for a, b in [("pupil_change", "gsr_change"), ("pupil_change", "arousal"), ("gsr_change", "arousal"),
             ("pupil_change", "valence")]:
    m = tr[[a, b]].dropna()
    if len(m) > 5:
        print(f"  {a:13s} vs {b:12s}: r = {np.corrcoef(m[a], m[b])[0, 1]:+.2f}  (n={len(m)})")
if len(tr):
    ax[1, 1].scatter(tr.gsr_change, tr.pupil_change, s=15)
    ax[1, 1].set_title("6a. Per video: pupil change vs GSR change")
    ax[1, 1].set_xlabel("GSR change")
    ax[1, 1].set_ylabel("pupil change")
    ax[1, 2].scatter(tr.arousal, tr.pupil_change, s=15)
    ax[1, 2].set_title("6b. Per video: pupil change vs arousal rating")
    ax[1, 2].set_xlabel("arousal rating")
    ax[1, 2].set_ylabel("pupil change")

plt.tight_layout()
out = Path.home() / "data_checks" / "check_pupil.png"; out.parent.mkdir(exist_ok=True)
plt.savefig(out, dpi=100)
print(f"\nSaved plot: {out}")
print("Note: one participant only - these are feasibility checks, not results.")
