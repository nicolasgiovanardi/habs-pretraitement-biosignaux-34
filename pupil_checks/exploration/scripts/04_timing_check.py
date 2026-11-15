"""
Check on every downloaded participant: do people move WHEN the artefact markers say,
or later?

For each instruction (blink, eyes L/R, eyes up/down, turn head, tilt head) it looks at
the signal that should move, from 5 s before to 25 s after the marker:
  blink        -> % of pupil samples lost
  eyes L/R     -> gaze x movement
  eyes up/down -> gaze y movement
  turn head    -> eyeball centre x movement
  tilt head    -> eyeball centre y movement
and finds when the movement actually peaks.

Then it recomputes the eye-angle R2 in the marked window vs the shifted window.

Uses participants already in ~/data/PREPROCESSED (no download).
Run:  python timing_check.py
Output: ~/team_plots/timing_check.png and printed table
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
DS = 20          # 1000 Hz -> 50 Hz
FS = 1000 / DS
PRE, POST = 5, 25

L = "pupildiameter_le"
CHS = ["gaze_x", "gaze_y", L, "eyeballcenterx_l", "eyeballcentery_l"]
TASKS = {  # name: (marker, signal, kind)
    "blink":        (10006, L, "loss"),
    "eyes L/R":     (10008, "gaze_x", "move"),
    "eyes up/down": (10010, "gaze_y", "move"),
    "turn head":    (10012, "eyeballcenterx_l", "move"),
    "tilt head":    (10014, "eyeballcentery_l", "move"),
}


def load(path):
    raw = mne.io.read_raw_bdf(path, preload=False)
    chs = [c for c in CHS if c in raw.ch_names]
    X = raw.get_data(picks=chs)[:, ::DS]
    df = pd.DataFrame(X.T, columns=chs)
    ann = {}
    for t, d in zip(raw.annotations.onset, raw.annotations.description):
        try:
            ann.setdefault(int(float(d)), float(t))
        except ValueError:
            pass
    return df, ann


def activity(df, col, kind):
    x = df[col].to_numpy(dtype=float)
    if kind == "loss":
        med = np.nanmedian(x)
        bad = (~np.isfinite(x)) | (x < 0.6 * med)
        return pd.Series(bad.astype(float)).rolling(int(FS), center=True, min_periods=1).mean().to_numpy()
    # movement = rolling std over 1 s, relative to the person's own typical level
    s = pd.Series(x).rolling(int(FS), center=True, min_periods=5).std().to_numpy()
    return s / np.nanmedian(s)


def r2(y, X):
    m = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    if m.sum() < 20:
        return np.nan
    A = np.column_stack([X[m], np.ones(m.sum())])
    coef, *_ = np.linalg.lstsq(A, y[m], rcond=None)
    return 1 - (y[m] - A @ coef).var() / y[m].var()


def clean(p):
    p = np.asarray(p, float).copy()
    med = np.nanmedian(p)
    p[(p < 0.6 * med) | (p > 1.6 * med)] = np.nan
    return p


files = sorted(D.glob("*/*artefact*.bdf"))
print(f"Participants with an artefact recording: {len(files)}")
tt = np.arange(-PRE * FS, POST * FS) / FS
curves = {k: [] for k in TASKS}
rows = []

for f in files:
    pid = f.parent.name
    df, ann = load(f)
    row = {"participant": pid}
    for name, (code, col, kind) in TASKS.items():
        if code not in ann or col not in df:
            continue
        act = activity(df, col, kind)
        i0 = int(round(ann[code] * FS))
        idx = np.arange(i0 - PRE * FS, i0 + POST * FS).astype(int)
        seg = np.full(len(idx), np.nan)
        ok = (idx >= 0) & (idx < len(act))
        seg[ok] = act[idx[ok]]
        curves[name].append(seg)
        sm = pd.Series(seg).rolling(int(2 * FS), center=True, min_periods=1).mean().to_numpy()
        after = tt >= 0
        row[f"peak_{name}"] = tt[after][np.nanargmax(sm[after])]
        inside = np.nanmean(seg[(tt >= 0) & (tt < 5)])
        later = np.nanmean(seg[(tt >= 5) & (tt < 15)])
        row[f"inside_{name}"] = inside
        row[f"later_{name}"] = later
    rows.append(row)

R = pd.DataFrame(rows)

print("\n" + "=" * 72 + "\nWHEN DOES THE MOVEMENT ACTUALLY HAPPEN? (seconds after the marker)\n" + "=" * 72)
print("  marked window = 0-5 s.  'later' = 5-15 s after the marker")
shift = {}
for name in TASKS:
    c = f"peak_{name}"
    if c not in R:
        continue
    p = R[c].dropna()
    ins, lat = R[f"inside_{name}"], R[f"later_{name}"]
    n_later = int((lat > ins).sum())
    shift[name] = float(p.median())
    print(f"  {name:13s} peak median {p.median():5.1f} s  [range {p.min():.1f}-{p.max():.1f}]   "
          f"more movement later than inside: {n_later}/{len(p)} people")

# ---------- R2 of pupil on gaze: marked window vs shifted window ----------
print("\n" + "=" * 72 + "\nEYE-ANGLE EFFECT: marked window vs shifted window (R2 pupil ~ gaze)\n" + "=" * 72)
r2rows = []
for f in files:
    pid = f.parent.name
    df, ann = load(f)
    p = clean(df[L]) if L in df else None
    if p is None:
        continue
    G = df[["gaze_x", "gaze_y"]].to_numpy()
    rest = r2(p[int(ann[10000] * FS):int(ann[10001] * FS)], G[int(ann[10000] * FS):int(ann[10001] * FS)]) \
        if 10000 in ann and 10001 in ann else np.nan
    rr = {"participant": pid, "quiet rest": rest}
    for name in ["eyes L/R", "eyes up/down"]:
        code = TASKS[name][0]
        if code not in ann:
            continue
        s = shift.get(name, 0)
        a0, a1 = int(ann[code] * FS), int((ann[code] + 5) * FS)
        b0 = int((ann[code] + max(s - 2.5, 0)) * FS)
        b1 = b0 + int(5 * FS)
        rr[f"{name} marked"] = r2(p[a0:a1], G[a0:a1])
        rr[f"{name} shifted"] = r2(p[b0:b1], G[b0:b1])
    r2rows.append(rr)
Q = pd.DataFrame(r2rows)
print(Q.round(2).to_string(index=False))
for name in ["eyes L/R", "eyes up/down"]:
    if f"{name} shifted" in Q:
        m = Q[["quiet rest", f"{name} marked", f"{name} shifted"]].dropna()
        print(f"\n  {name}: median R2 rest {m['quiet rest'].median():.2f} | marked {m[f'{name} marked'].median():.2f}"
              f" | shifted {m[f'{name} shifted'].median():.2f}")
        print(f"    shifted > rest for {(m[f'{name} shifted'] > m['quiet rest']).sum()}/{len(m)} people "
              f"(marked > rest: {(m[f'{name} marked'] > m['quiet rest']).sum()}/{len(m)})")

R.merge(Q, on="participant", how="left").to_csv(OUT / "timing_check.csv", index=False)

# ---------- plot ----------
fig, ax = plt.subplots(2, 3, figsize=(19, 10))
ax = ax.ravel()
for a, name in zip(ax, TASKS):
    cs = np.array(curves[name])
    if not len(cs):
        continue
    for c in cs:
        a.plot(tt, c, color="gray", alpha=0.35, lw=0.8)
    a.plot(tt, np.nanmedian(cs, axis=0), color="red", lw=2.5, label="median of everyone")
    a.axvspan(0, 5, color="orange", alpha=0.25, label="marked window (0-5 s)")
    a.axvline(0, color="k", lw=0.8)
    a.set_title(f"{name}: movement peaks ~{shift.get(name, np.nan):.1f} s after the marker")
    a.set_xlabel("seconds after marker")
    a.set_ylabel("% pupil lost" if TASKS[name][2] == "loss" else "movement (× person's normal)")
    a.legend(fontsize=8)
if len(Q):
    cols = [c for c in ["quiet rest", "eyes L/R marked", "eyes L/R shifted",
                        "eyes up/down marked", "eyes up/down shifted"] if c in Q]
    a = ax[5]
    a.boxplot([Q[c].dropna() for c in cols])
    a.set_xticks(range(1, len(cols) + 1))
    a.set_xticklabels([c.replace(" ", "\n", 1) for c in cols], fontsize=9)
    for i, c in enumerate(cols):
        a.scatter(np.full(Q[c].notna().sum(), i + 1), Q[c].dropna(), s=15)
    a.set_ylabel("R² of pupil on gaze")
    a.set_title("Eye-angle effect: marked vs shifted window")
fig.suptitle(f"Timing check on {len(files)} participants: do people move when the marker says?",
             fontsize=15, fontweight="bold")
fig.tight_layout()
fig.savefig(OUT / "timing_check.png", dpi=120)
print(f"\nSaved {OUT/'timing_check.png'} and {OUT/'timing_check.csv'}")
