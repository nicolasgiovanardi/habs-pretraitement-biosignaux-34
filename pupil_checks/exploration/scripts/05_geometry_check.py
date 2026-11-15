"""
Geometry check on every downloaded participant (no download needed).

Tests:
  1. Real eye movements: find when the eyes actually move (from gaze speed), not from labels
  2. U-shape: does the pupil look smaller when looking far left/right/up/down?
  3. Pupil vs optical axis z ("how straight the eye faces the camera") and vs eyeball distance
  4. THE CORRECTION: learn the geometry effect on the artefact recording (calibration),
     apply it to the video sessions, and compare with raw data and simple gaze regression
  5. Pick-the-better-eye: is the left-right pupil difference explained by which eye faces
     its camera better?
  6. Body ruler: distance between the two eyeballs should never change; does it, and does
     that line up with left-right disagreement?

All pupil / geometry signals are high-pass filtered (5 s running median removed) so slow
drift over the session cannot create fake correlations.

Run:    python geometry_check.py
Output: ~/data_checks/geometry_check.png, geometry_check.csv and a printed summary
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import mne
from pathlib import Path

mne.set_log_level("WARNING")
D = Path.home() / "data" / "PREPROCESSED"
OUT = Path.home() / "data_checks"
OUT.mkdir(exist_ok=True)
DS = 20
FS = 1000 / DS          # 50 Hz
HP = int(5 * FS)        # 5 s window for drift removal

L, R = "pupildiameter_le", "pupildiameter_ri"
AXL = ["opticalaxisx_lef", "opticalaxisy_lef", "opticalaxisz_lef"]
AXR = ["opticalaxisx_rig", "opticalaxisy_rig", "opticalaxisz_rig"]
ECL = ["eyeballcenterx_l", "eyeballcentery_l", "eyeballcenterz_l"]
ECR = ["eyeballcenterx_r", "eyeballcentery_r", "eyeballcenterz_r"]
CHS = ["gaze_x", "gaze_y", L, R] + AXL + AXR + ECL + ECR
EYE_MOVE_CODES = {10008: "eyes L/R", 10010: "eyes up/down"}


# ---------------- helpers ----------------
def load(path):
    raw = mne.io.read_raw_bdf(path, preload=False)
    chs = [c for c in CHS if c in raw.ch_names]
    df = pd.DataFrame(raw.get_data(picks=chs)[:, ::DS].T, columns=chs)
    df["t"] = np.arange(len(df)) / FS
    ann = {}
    for t, d in zip(raw.annotations.onset, raw.annotations.description):
        try:
            ann.setdefault(int(float(d)), float(t))
        except ValueError:
            pass
    return df, ann


def clean(p):
    p = np.asarray(p, float).copy()
    med = np.nanmedian(p)
    p[~np.isfinite(p) | (p < 0.6 * med) | (p > 1.6 * med)] = np.nan
    # also drop 100 ms around each gap (blink edges)
    bad = pd.Series(np.isnan(p)).rolling(int(0.2 * FS), center=True, min_periods=1).max().astype(bool).to_numpy()
    p[bad] = np.nan
    return p


def hp(x):
    """remove slow drift: subtract 5 s running median"""
    s = pd.Series(np.asarray(x, float))
    return (s - s.rolling(HP, center=True, min_periods=HP // 4).median()).to_numpy()


def corr(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b)
    return np.corrcoef(a[m], b[m])[0, 1] if m.sum() > 50 else np.nan


def fit(y, X):
    m = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    if m.sum() < 100:
        return None
    A = np.column_stack([X[m], np.ones(m.sum())])
    coef, *_ = np.linalg.lstsq(A, y[m], rcond=None)
    return coef


def apply(y, X, coef):
    if coef is None:
        return np.full_like(y, np.nan)
    return y - (np.column_stack([X, np.ones(len(X))]) @ coef - coef[-1])


def features(df, side="l"):
    ax, ec, pu = (AXL, ECL, L) if side == "l" else (AXR, ECR, R)
    p = hp(clean(df[pu]))
    geo = np.column_stack([hp(df[ax[2]]),            # how straight the eye faces the camera
                           hp(df[ax[0]] ** 2),       # U-shape left/right
                           hp(df[ax[1]] ** 2),       # U-shape up/down
                           hp(df[ec[2]])])           # distance to camera
    gaze = np.column_stack([hp(df["gaze_x"]), hp(df["gaze_y"])])  # simple linear baseline
    return p, geo, gaze


def binned(x, y, edges):
    idx = np.digitize(x, edges)
    return np.array([np.nanmean(y[idx == i]) if np.sum((idx == i) & np.isfinite(y)) > 30 else np.nan
                     for i in range(1, len(edges))])


# ---------------- run ----------------
people = sorted({f.parent.name for f in D.glob("*/*artefact*.bdf")})
print(f"Participants with artefact + video: {len(people)}  {people}")
rows, curves = [], {"gx": [], "gy": [], "az": [], "ez": []}
gx_edges = np.linspace(-1.5, 1.5, 13)
az_edges = np.linspace(-2.5, 2.5, 11)
example = None

for pid in people:
    P = D / pid
    art = next(P.glob("*artefact*.bdf"))
    vids = sorted(P.glob("*emotion-video*.bdf"))
    if not vids:
        continue
    print(f"\n=== {pid} ===")
    adf, aann = load(art)
    row = {"participant": pid}

    # ---- 1. real eye movements from gaze speed ----
    speed = np.hypot(np.gradient(adf["gaze_x"].to_numpy()), np.gradient(adf["gaze_y"].to_numpy()))
    act = pd.Series(speed).rolling(int(FS), center=True, min_periods=1).mean().to_numpy()
    thr = 3 * np.nanmedian(act)
    moving = act > thr
    for code, name in EYE_MOVE_CODES.items():
        if code in aann:
            t0 = aann[code]
            win = (adf.t >= t0) & (adf.t < t0 + 5)
            nxt = (adf.t >= t0 + 5) & (adf.t < t0 + 15)
            row[f"moving_in_label_{name}"] = moving[win].mean()
            row[f"moving_after_{name}"] = moving[nxt].mean()
    row["pct_time_moving_artefact"] = moving.mean() * 100
    if example is None:
        example = (pid, adf.t.to_numpy(), act, thr, aann)

    # ---- calibration on the artefact recording (both eyes) ----
    coefs = {}
    for side in "lr":
        p, geo, gaze = features(adf, side)
        coefs[side] = (fit(p, geo), fit(p, gaze))

    # ---- apply to video sessions ----
    acc = {k: [] for k in ["raw_az", "gz_az", "ours_az", "raw_lr", "gz_lr", "ours_lr", "self_az",
                           "lr_diff_vs_az_diff", "iod_sd", "iod_flag_lr"]}
    for v in vids:
        vdf, _ = load(v)
        out = {}
        for side in "lr":
            p, geo, gaze = features(vdf, side)
            out[side] = dict(raw=p, gz=apply(p, gaze, coefs[side][1]), ours=apply(p, geo, coefs[side][0]),
                             az=geo[:, 0])
            if side == "l":
                own = fit(p, geo)  # upper bound: fitted on the video itself
                acc["self_az"].append(corr(apply(p, geo, own), geo[:, 0]))
        for k in ["raw", "gz", "ours"]:
            acc[f"{k}_az"].append(corr(out["l"][k], out["l"]["az"]))
            acc[f"{k}_lr"].append(corr(out["l"][k], out["r"][k]))
        # 5. pick-the-better-eye
        acc["lr_diff_vs_az_diff"].append(corr(out["l"]["raw"] - out["r"]["raw"],
                                              out["l"]["az"] - out["r"]["az"]))
        # 6. body ruler: distance between eyeballs
        iod = np.linalg.norm(vdf[ECL].to_numpy() - vdf[ECR].to_numpy(), axis=1)
        acc["iod_sd"].append(np.nanstd(iod))
        med = np.nanmedian(iod)
        off = np.abs(iod - med) > 3 * np.nanmedian(np.abs(iod - med)) * 1.4826
        lr_gap = np.abs(clean(vdf[L]) - clean(vdf[R]))
        acc["iod_flag_lr"].append(np.nanmean(lr_gap[off]) / np.nanmean(lr_gap[~off]))
        row["eye_distance_mm"] = med
        # 2-3. U-shape curves (first video only)
        if v == vids[0]:
            pl = out["l"]["raw"]
            z = lambda x: (x - np.nanmean(x)) / np.nanstd(x)
            curves["gx"].append(binned(z(vdf["gaze_x"].to_numpy()), pl, gx_edges))
            curves["gy"].append(binned(z(vdf["gaze_y"].to_numpy()), pl, gx_edges))
            curves["az"].append(binned(z(out["l"]["az"]), pl, az_edges))
            curves["ez"].append(binned(z(hp(vdf["eyeballcenterz_l"])), pl, az_edges))
    for k, v in acc.items():
        row[k] = np.nanmean(v)
    rows.append(row)
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()})

S = pd.DataFrame(rows)
S.to_csv(OUT / "geometry_check.csv", index=False)

# ---------------- printed summary ----------------
def med(c):
    v = S[c].dropna()
    return f"{v.median():+.3f} [{v.quantile(.25):+.3f} to {v.quantile(.75):+.3f}]"

n = len(S)
print("\n" + "=" * 75 + f"\nSUMMARY ({n} people, median [25%-75%])\n" + "=" * 75)
print("\n1. REAL EYE MOVEMENTS (share of time eyes move fast)")
for name in EYE_MOVE_CODES.values():
    a, b = S[f"moving_in_label_{name}"], S[f"moving_after_{name}"]
    print(f"   {name:13s} inside label {a.median():.0%} | 5-15 s after {b.median():.0%} | later > inside for {(b > a).sum()}/{n}")

print("\n3-4. CORRELATION OF PUPIL WITH 'HOW STRAIGHT THE EYE FACES THE CAMERA' (video, drift removed)")
print("     closer to 0 after cleaning = geometry removed")
print(f"   raw pupil                 {med('raw_az')}")
print(f"   simple gaze regression    {med('gz_az')}")
print(f"   ours (geometry, calibrated on artefact) {med('ours_az')}")
print(f"   upper bound (fitted on video itself)    {med('self_az')}")
print(f"   ours closer to 0 than raw for {(S.ours_az.abs() < S.raw_az.abs()).sum()}/{n} people")
print(f"   ours closer to 0 than gaze regression for {(S.ours_az.abs() < S.gz_az.abs()).sum()}/{n} people")

print("\n   LEFT-RIGHT AGREEMENT of fast pupil changes (higher = better)")
print(f"   raw {med('raw_lr')} | gaze regression {med('gz_lr')} | ours {med('ours_lr')}")
print(f"   ours better than raw for {(S.ours_lr > S.raw_lr).sum()}/{n} people")

print("\n5. PICK THE BETTER EYE: does (L-R pupil) follow (L-R facing the camera)?")
print(f"   r = {med('lr_diff_vs_az_diff')}  (positive = the eye facing its camera less looks smaller)")

print("\n6. BODY RULER: distance between the eyeballs")
print(f"   median distance {S.eye_distance_mm.median():.1f} mm (adults ~ 60-65 mm), wobble SD {med('iod_sd')} mm")
print(f"   L-R pupil gap is {S.iod_flag_lr.median():.2f}x larger when eye distance is off (>1 = ruler catches errors)")

# ---------------- plots ----------------
fig, ax = plt.subplots(2, 4, figsize=(24, 11))
ax = ax.ravel()

# a. real movement vs labels (example person)
pid, t, act, thr, ann = example
ax[0].plot(t, act, lw=0.6)
ax[0].axhline(thr, color="r", ls="--", label="'eyes moving' threshold")
for code, name in EYE_MOVE_CODES.items():
    if code in ann:
        ax[0].axvspan(ann[code], ann[code] + 5, color="orange", alpha=0.3)
        ax[0].text(ann[code], ax[0].get_ylim()[1] * 0.9, name, fontsize=8)
ax[0].set_xlim(ann.get(10006, 60) - 5, ann.get(10018, 140) + 10)
ax[0].set_title(f"1. {pid}: when eyes really move (orange = label)")
ax[0].set_xlabel("time (s)"); ax[0].set_ylabel("gaze speed"); ax[0].legend(fontsize=8)

# b. movement inside vs after label, per person
cols = [c for name in EYE_MOVE_CODES.values() for c in (f"moving_in_label_{name}", f"moving_after_{name}")]
for _, r_ in S.iterrows():
    ax[1].plot(range(len(cols)), [r_[c] * 100 for c in cols], "o-", color="gray", alpha=0.5)
ax[1].set_xticks(range(len(cols)))
ax[1].set_xticklabels(["L/R\ninside", "L/R\n5-15 s after", "up/down\ninside", "up/down\n5-15 s after"])
ax[1].set_ylabel("% time eyes moving"); ax[1].set_title("1. Movement inside vs after the label (each line = person)")

# c-f. U-shapes
for a, key, edges, xl, ttl in [(ax[2], "gx", gx_edges, "gaze x (z-score): left ← → right", "2. Pupil vs looking left/right"),
                               (ax[3], "gy", gx_edges, "gaze y (z-score): up ↕ down", "2. Pupil vs looking up/down"),
                               (ax[4], "az", az_edges, "optical axis z: ← less | more straight →", "3. Pupil vs facing the camera"),
                               (ax[5], "ez", az_edges, "eyeball z (z-score): distance", "3. Pupil vs head distance")]:
    xc = (edges[:-1] + edges[1:]) / 2
    cs = np.array(curves[key])
    for c in cs:
        a.plot(xc, c, color="gray", alpha=0.5)
    if len(cs):
        a.plot(xc, np.nanmedian(cs, axis=0), color="red", lw=3, label="median")
    a.axhline(0, color="k", lw=0.7)
    a.set_xlabel(xl); a.set_ylabel("pupil (drift removed)"); a.set_title(ttl); a.legend(fontsize=8)

# g. correction comparison
x = np.arange(n); w = 0.27
ax[6].bar(x - w, S.raw_az.abs(), w, label="raw")
ax[6].bar(x, S.gz_az.abs(), w, label="simple gaze regression")
ax[6].bar(x + w, S.ours_az.abs(), w, label="ours (geometry)")
ax[6].set_xticks(x); ax[6].set_xticklabels(S.participant, rotation=45)
ax[6].set_ylabel("|r| pupil vs facing-camera (lower = cleaner)")
ax[6].set_title("4. Geometry left in the pupil after cleaning (video)")
ax[6].legend(fontsize=8)

# h. left-right agreement
ax[7].bar(x - w, S.raw_lr, w, label="raw")
ax[7].bar(x, S.gz_lr, w, label="simple gaze regression")
ax[7].bar(x + w, S.ours_lr, w, label="ours (geometry)")
ax[7].set_xticks(x); ax[7].set_xticklabels(S.participant, rotation=45)
ax[7].set_ylabel("left-right r (higher = better)")
ax[7].set_title("4. Do the two eyes agree more after cleaning?")
ax[7].legend(fontsize=8)

fig.suptitle(f"Geometry check on {n} participants (drift removed, calibrated on artefact, tested on videos)",
             fontsize=15, fontweight="bold")
fig.tight_layout()
fig.savefig(OUT / "geometry_check.png", dpi=110)
print(f"\nSaved {OUT/'geometry_check.png'} and {OUT/'geometry_check.csv'}")
