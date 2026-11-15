"""
Team plots: does the pupil-geometry idea work? (participant P001)

Makes 7 clear figures, each with its key number in the title:
  1_data_availability.png   how much pupil data is usable, and over the session
  2_left_vs_right.png       do the two pupils agree? where does only one change?
  3_geometry_effect.png     how much pupil size depends on eye angle / head position, per block
  4_artefact_timeline.png   the artefact recording with every block labelled
  5_geometry_scatter.png    pupil vs gaze and vs head distance in the movement blocks
  6_correlation_matrix.png  correlations between all eye channels and GSR (video)
  7_video_trials.png        per video: pupil change vs GSR change vs arousal rating
Plus all_plots.pdf with every figure.

Run:  python ~/team_plots.py
Output folder: ~/team_plots/
"""
import mne
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from pathlib import Path

mne.set_log_level("WARNING")
PID = "P001"
D = Path.home() / "data"
P = D / "PREPROCESSED" / PID
OUT = Path.home() / "data_checks"
OUT.mkdir(exist_ok=True)
DS = 20  # 1000 Hz -> 50 Hz
plt.rcParams.update({"font.size": 11, "axes.titlesize": 13, "axes.titleweight": "bold"})

L, R = "pupildiameter_le", "pupildiameter_ri"
GAZE = ["gaze_x", "gaze_y"]
AXIS = ["opticalaxisx_lef", "opticalaxisy_lef", "opticalaxisz_lef"]
POS = ["eyeballcenterx_l", "eyeballcentery_l", "eyeballcenterz_l"]
EYE = GAZE + [L, R] + POS + AXIS + ["eyeballcenterx_r", "eyeballcentery_r", "eyeballcenterz_r",
                                    "opticalaxisx_rig", "opticalaxisy_rig", "opticalaxisz_rig"]
BLOCKS = {"quiet rest": 10000, "eyes L/R": 10008, "eyes up/down": 10010, "turn head": 10012,
          "tilt head": 10014, "jaw clench": 10016, "swallow": 10018}
COLORS = {"quiet rest": "#9e9e9e", "eyes L/R": "#1f77b4", "eyes up/down": "#17becf",
          "turn head": "#ff7f0e", "tilt head": "#d62728", "jaw clench": "#9467bd", "swallow": "#2ca02c"}


# ---------------- helpers ----------------
def load(path):
    raw = mne.io.read_raw_bdf(path, preload=False)
    chs = [c for c in EYE + ["GSR"] if c in raw.ch_names]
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
    m = np.isfinite(a) & np.isfinite(b)
    return np.corrcoef(a[m], b[m])[0, 1] if m.sum() > 5 else np.nan


def span(ann, code):
    t0 = next((t for t, c in ann if c == code), None)
    if t0 is None:
        return None
    t1 = next((t for t, c in ann if c == code + 1 and t > t0), None)
    return (t0, t1) if t1 else None


def save(fig, name, pdf):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=130)
    pdf.savefig(fig)
    plt.close(fig)
    print("saved", OUT / name)


files = {f.name: load(f) for f in sorted(P.glob("*.bdf"))}
video = {k: v for k, v in files.items() if "emotion-video" in k}
art_name = next((k for k in files if "artefact" in k), None)
short = lambda n: n.replace(f"{PID}_", "").replace("_multimodal.bdf", "").replace("_task-", " ")

with PdfPages(OUT / "all_plots.pdf") as pdf:

    # ---------- 1. Data availability ----------
    fig, ax = plt.subplots(1, 2, figsize=(15, 5))
    names, vl, vr, vb = [], [], [], []
    for n, (df, _) in files.items():
        a, b = valid(df[L].to_numpy()), valid(df[R].to_numpy())
        names.append(short(n)); vl.append(a.mean() * 100); vr.append(b.mean() * 100); vb.append((a & b).mean() * 100)
    x = np.arange(len(names))
    ax[0].bar(x - 0.27, vl, 0.27, label="left"); ax[0].bar(x, vr, 0.27, label="right"); ax[0].bar(x + 0.27, vb, 0.27, label="both")
    ax[0].axhline(80, color="r", ls="--", label="80% (papers drop trials below this)")
    ax[0].set_xticks(x); ax[0].set_xticklabels(names, rotation=20, ha="right"); ax[0].set_ylim(0, 105)
    ax[0].set_ylabel("% valid pupil samples"); ax[0].legend(fontsize=9)
    ax[0].set_title("Most pupil data is usable\n(resting is lower because of 60 s eyes closed)")
    for n, (df, _) in video.items():
        mins = (df.t // 60).astype(int)
        pm = pd.Series(valid(df[L].to_numpy()) & valid(df[R].to_numpy())).groupby(mins).mean() * 100
        slope = np.polyfit(pm.index, pm.values, 1)[0] if len(pm) > 2 else np.nan
        ax[1].plot(pm.index, pm.values, marker="o", label=f"{short(n)} (trend {slope:+.2f}%/min)")
    ax[1].set_xlabel("minute into the video session"); ax[1].set_ylabel("% valid (both eyes)")
    ax[1].set_title("Does data quality drop as the session goes on?"); ax[1].legend(fontsize=9)
    save(fig, "1_data_availability.png", pdf)

    # ---------- 2. Left vs right ----------
    df, _ = next(iter(video.values()))
    l, r = clean(df[L]), clean(df[R])
    m = np.isfinite(l) & np.isfinite(r)
    dl, dr = np.diff(l), np.diff(r)
    win = 10  # 0.2 s at 50 Hz
    cl = pd.Series(l).diff(win).to_numpy(); cr = pd.Series(r).diff(win).to_numpy()
    d = cl - cr
    mad = np.nanmedian(np.abs(d - np.nanmedian(d))) * 1.4826
    one_eye = np.abs(d - np.nanmedian(d)) > 4 * mad
    fig, ax = plt.subplots(1, 3, figsize=(18, 5))
    idx = np.where(m)[0][::20]
    ax[0].scatter(l[idx], r[idx], s=3, alpha=0.3)
    lo, hi = np.nanpercentile(l, 1), np.nanpercentile(l, 99)
    ax[0].plot([lo, hi], [lo, hi], "k--", lw=1)
    ax[0].set_xlabel("left pupil"); ax[0].set_ylabel("right pupil")
    ax[0].set_title(f"Pupil size: left vs right\nr = {corr(l, r):.2f}  (changes only r = {corr(dl, dr):.2f})")
    # 30 s example window with the most one-eye events
    counts = pd.Series(one_eye.astype(int)).rolling(1500).sum()
    end = int(np.nanargmax(counts.to_numpy())) if counts.notna().any() else 1500
    s0 = max(0, end - 1500)
    seg = slice(s0, s0 + 1500)
    ax[1].plot(df.t.iloc[seg], l[seg], label="left"); ax[1].plot(df.t.iloc[seg], r[seg], label="right")
    ev = np.where(one_eye[seg])[0] + s0
    ax[1].scatter(df.t.iloc[ev], np.nanmax(np.c_[l[ev], r[ev]], axis=1), color="red", s=12, zorder=3, label="only one eye changed")
    ax[1].set_xlabel("time (s)"); ax[1].set_ylabel("pupil size")
    ax[1].set_title(f"One-eye changes = likely sensor errors\n{np.nanmean(one_eye):.1%} of moments flagged"); ax[1].legend(fontsize=9)
    gap = np.abs(l[m] - r[m])
    ax[2].hist(gap, bins=80, color="gray")
    ax[2].axvline(0.4, color="r", ls="--", label="0.4 mm (clinical anisocoria limit)")
    ax[2].set_xlabel("|left − right| (mm)"); ax[2].set_ylabel("count")
    ax[2].set_title(f"Left–right gap: {np.mean(gap > 0.4):.1%} of samples above 0.4 mm"); ax[2].legend(fontsize=9)
    save(fig, "2_left_vs_right.png", pdf)

    if art_name:
        adf, aann = files[art_name]
        # ---------- 3. Geometry effect per block ----------
        rows = []
        for name, code in BLOCKS.items():
            sp = span(aann, code)
            if not sp:
                continue
            b = adf[(adf.t >= sp[0]) & (adf.t <= sp[1])]
            p = clean(b[L])
            rows.append(dict(block=name, gaze=r2(p, b[GAZE].to_numpy()), axis=r2(p, b[AXIS].to_numpy()),
                             position=r2(p, b[POS].to_numpy())))
        g = pd.DataFrame(rows).set_index("block")
        fig, ax = plt.subplots(figsize=(13, 5.5))
        g.plot.bar(ax=ax, color=["#1f77b4", "#ff7f0e", "#2ca02c"], width=0.8)
        ax.set_ylabel("R²  (share of pupil change explained)")
        ax.set_xticklabels(g.index, rotation=0)
        base = g.loc["quiet rest", "gaze"] if "quiet rest" in g.index else np.nan
        mv = g.loc[[i for i in ["eyes L/R", "eyes up/down"] if i in g.index], "gaze"].mean()
        ax.set_title(f"Pupil size depends on eye angle when the eyes move\n"
                     f"gaze explains {base:.0%} in quiet rest vs {mv:.0%} in eye-movement blocks (papers: 9–20%)")
        ax.legend(["gaze (screen x, y)", "optical axis (3D direction)", "eyeball position (3D)"])
        for c in ax.containers:
            ax.bar_label(c, fmt="%.2f", fontsize=8)
        save(fig, "3_geometry_effect.png", pdf)

        # ---------- 4. Artefact timeline ----------
        fig, ax = plt.subplots(4, 1, figsize=(16, 10), sharex=True)
        ax[0].plot(adf.t, clean(adf[L]), lw=0.7, label="left"); ax[0].plot(adf.t, clean(adf[R]), lw=0.7, label="right")
        ax[0].set_ylabel("pupil"); ax[0].legend(loc="upper right", fontsize=9)
        ax[1].plot(adf.t, adf["gaze_x"], lw=0.7); ax[1].set_ylabel("gaze x")
        ax[2].plot(adf.t, adf["gaze_y"], lw=0.7); ax[2].set_ylabel("gaze y")
        ax[3].plot(adf.t, adf["eyeballcenterz_l"], lw=0.7); ax[3].set_ylabel("eyeball z\n(distance)")
        for name, code in BLOCKS.items():
            sp = span(aann, code)
            if sp:
                for a in ax:
                    a.axvspan(sp[0], sp[1], color=COLORS[name], alpha=0.2)
                ax[0].text(sp[0], ax[0].get_ylim()[1], name, fontsize=9, va="bottom", rotation=20)
        ax[-1].set_xlabel("time (s)")
        fig.suptitle("Artefact recording: what happens to the pupil when eyes and head move (nothing emotional)", fontweight="bold")
        save(fig, "4_artefact_timeline.png", pdf)

        # ---------- 5. Geometry scatter ----------
        fig, ax = plt.subplots(1, 3, figsize=(18, 5))
        for a, (bname, xcol, xlab) in zip(ax, [("eyes L/R", "gaze_x", "gaze x (left ↔ right)"),
                                               ("eyes up/down", "gaze_y", "gaze y (up ↕ down)"),
                                               ("turn head", "eyeballcenterz_l", "eyeball z (distance to camera)")]):
            sp = span(aann, BLOCKS[bname])
            if not sp:
                continue
            b = adf[(adf.t >= sp[0]) & (adf.t <= sp[1])]
            if bname == "turn head":
                sp2 = span(aann, BLOCKS["tilt head"])
                if sp2:
                    b = pd.concat([b, adf[(adf.t >= sp2[0]) & (adf.t <= sp2[1])]])
                bname = "head turn + tilt"
            p = clean(b[L]); xv = b[xcol].to_numpy()
            a.scatter(xv, p, s=8, alpha=0.6, color=COLORS.get(bname, "#d62728"))
            mm = np.isfinite(xv) & np.isfinite(p)
            if mm.sum() > 5:
                k = np.polyfit(xv[mm], p[mm], 1); xs = np.linspace(xv[mm].min(), xv[mm].max(), 50)
                a.plot(xs, np.polyval(k, xs), "k--")
            a.set_xlabel(xlab); a.set_ylabel("left pupil")
            a.set_title(f"{bname}: r = {corr(xv, p):+.2f}")
        fig.suptitle("Fake pupil changes from eye angle and head distance", fontweight="bold")
        save(fig, "5_geometry_scatter.png", pdf)

    # ---------- 6. Correlation matrix ----------
    df, _ = next(iter(video.values()))
    cols = [c for c in [L, R] + GAZE + AXIS + POS + ["GSR"] if c in df]
    cdf = df[cols].copy()
    cdf[L], cdf[R] = clean(cdf[L]), clean(cdf[R])
    cm = cdf.corr()
    fig, ax = plt.subplots(figsize=(10, 8.5))
    im = ax.imshow(cm, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols, rotation=60, ha="right", fontsize=9)
    ax.set_yticks(range(len(cols))); ax.set_yticklabels(cols, fontsize=9)
    for i in range(len(cols)):
        for j in range(len(cols)):
            ax.text(j, i, f"{cm.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("Correlations during the video session\n(pupil rows vs geometry columns = geometry leaking into pupil size)")
    save(fig, "6_correlation_matrix.png", pdf)

    # ---------- 7. Video trials ----------
    labels = pd.read_csv(D / "labels_train.csv", na_values=["TESTSUBJECT"])
    lab = labels[labels.participant_id == PID]
    rows = []
    for n, (df, ann) in video.items():
        day = int(n.split("_")[1].split("-")[1])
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
            rows.append(dict(pupil=np.nanmean(clean(dur[L])) - np.nanmean(clean(pre[L])),
                             gsr=dur["GSR"].mean() - pre["GSR"].mean(),
                             arousal=ld.loc[code, "rating_arousal"]))
    tr = pd.DataFrame(rows)
    fig, ax = plt.subplots(1, 3, figsize=(18, 5))
    for a, (xc, yc, xl, yl) in zip(ax, [("gsr", "pupil", "GSR change", "pupil change"),
                                        ("arousal", "pupil", "arousal rating", "pupil change"),
                                        ("arousal", "gsr", "arousal rating", "GSR change")]):
        mm = tr[[xc, yc]].dropna()
        a.scatter(mm[xc], mm[yc], s=20)
        if len(mm) > 5:
            k = np.polyfit(mm[xc], mm[yc], 1); xs = np.linspace(mm[xc].min(), mm[xc].max(), 50)
            a.plot(xs, np.polyval(k, xs), "k--")
        a.set_xlabel(xl); a.set_ylabel(yl)
        a.set_title(f"{yl} vs {xl}: r = {corr(mm[xc].to_numpy(), mm[yc].to_numpy()):+.2f}  (n={len(mm)})")
    fig.suptitle("Raw data, before cleaning: weak links because screen brightness dominates the pupil\n"
                 "(goal: these correlations should go UP after our cleaning; best paper reached r = 0.65)",
                 fontweight="bold")
    save(fig, "7_video_trials.png", pdf)

print(f"\nDone. Open the folder:  open {OUT}")
