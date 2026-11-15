# Redraws the run #9 plots from the numbers printed in the HABS job log.
# python pupil_checks/results_run9/make_results_plots.py
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

OUT = Path(__file__).parent
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})

M = ["gaze_linear\n(baseline)", "ours_U", "ours_U_down", "ours_full"]
C = ["#ff9800", "#2196f3", "#3f51b5", "#4caf50"]
N = 346

# numbers copied from HABS run #9 log (job 20261115T021021-10df0e)
beats = {
    "Less eye angle left in pupil": [221, 232, 250, 222],
    "Left & right eye agree more": [205, 203, 246, 295],
    "Less noise": [83, 33, 145, 54],
}
onset = [118, 119, 124, 111]  # out of 238
geom = [0.026, 0.022, 0.018, 0.023]
lr = [0.466, 0.473, 0.495, 0.643]
kept = [99.994, 99.994, 96.603, 88.885]

# ---------- 1. methods vs standard ----------
fig, ax = plt.subplots(1, 3, figsize=(18, 6))
for a, (t, v) in zip(ax, beats.items()):
    pct = np.array(v) / N * 100
    b = a.bar(range(4), pct, color=C)
    a.axhline(50, color="k", ls="--", lw=1)
    a.text(3.45, 51, "coin flip", fontsize=9, ha="right")
    for i, (p, k) in enumerate(zip(pct, v)):
        a.text(i, p + 1.5, f"{k}/{N}", ha="center", fontsize=10)
    a.set_xticks(range(4)); a.set_xticklabels(M, fontsize=10)
    a.set_ylim(0, 100); a.set_ylabel("% of people where it beats 'standard'")
    a.set_title(t, fontweight="bold")
fig.suptitle("Which cleaning beats the standard pipeline? (346 participants, held-out day)", fontsize=15, fontweight="bold")
fig.tight_layout(); fig.savefig(OUT / "01_methods_beat_standard.png", dpi=130); plt.close(fig)

# ---------- 2. trade-off: agreement vs data kept ----------
fig, ax = plt.subplots(1, 2, figsize=(15, 6))
a = ax[0]
a.bar(range(4), geom, color=C)
for i, v in enumerate(geom):
    a.text(i, v + 0.0005, f"{v:.3f}", ha="center")
a.set_xticks(range(4)); a.set_xticklabels(M, fontsize=10)
a.set_title("Eye angle left in the pupil (median R², lower = better)", fontweight="bold")
a = ax[1]
for i in range(4):
    a.scatter(kept[i], lr[i], s=400, color=C[i], zorder=3)
    off = {0: (-150, -25), 1: (-60, 14)}.get(i, (8, 8))
    a.annotate(M[i].replace("\n", " "), (kept[i], lr[i]), xytext=off, textcoords="offset points")
a.set_xlabel("% data kept"); a.set_ylabel("left-right agreement (median, higher = better)")
a.set_xlim(86, 102); a.set_ylim(0.43, 0.68)
a.set_title("Trade-off: cleaner vs how much data you keep", fontweight="bold")
a.text(87, 0.66, "ours_full: part of the gain is built in\n(it drops moments where the eyes disagree)", fontsize=9, color="#4caf50")
fig.tight_layout(); fig.savefig(OUT / "02_geometry_and_tradeoff.png", dpi=130); plt.close(fig)

# ---------- 3. per-person checks ----------
fig, ax = plt.subplots(1, 2, figsize=(15, 6))
a = ax[0]
items = [("Body ruler: L-R gap bigger\nwhen eye distance is off", 324, 344),
         ("Eyes move left/right later\nthan the artefact window", 145, 221),
         ("Eyes move up/down later\nthan the artefact window", 134, 221)]
for i, (t, k, n) in enumerate(items):
    a.barh(i, k / n * 100, color="#3f51b5")
    a.barh(i, 100 - k / n * 100, left=k / n * 100, color="#e0e0e0")
    a.text(k / n * 100 - 2, i, f"{k}/{n}", va="center", ha="right", color="white", fontweight="bold")
a.set_yticks(range(3)); a.set_yticklabels([t for t, _, _ in items]); a.invert_yaxis()
a.set_xlim(0, 100); a.set_xlabel("% of people")
a.set_title("Checks that hold across people", fontweight="bold")
a = ax[1]
bad = [("P028", 91.4), ("P029", 64.1), ("P094", 46.0), ("P020", 20.6), ("P130", 6.9)]
a.bar([b for b, _ in bad], [v for _, v in bad], color="#e91e63")
a.axhline(5.0, color="k", ls="--"); a.text(3.6, 9, "typical person: 5%", ha="center", fontsize=10)
for i, (_, v) in enumerate(bad):
    a.text(i, v + 1.5, f"{v:.0f}%", ha="center")
a.set_ylabel("% of time left & right pupil differ > 0.4 mm")
a.set_title("Worst recordings (candidates to exclude)", fontweight="bold")
fig.tight_layout(); fig.savefig(OUT / "03_per_person_checks.png", dpi=130); plt.close(fig)

# ---------- 4. arousal / gsr ----------
Mall = ["standard"] + M
Ca = ["#607d8b"] + C
ar = [0.005, 0.006, 0.008, 0.008, 0.012]
cr = [-0.006, -0.004, -0.002, -0.002, 0.001]
gs = [0.009, 0.008, 0.010, 0.011, 0.011]
fig, a = plt.subplots(figsize=(12, 6))
x = np.arange(5); w = 0.27
a.bar(x - w, ar, w, label="pupil vs arousal rating", color="#e91e63")
a.bar(x, cr, w, label="same, after crowd removes brightness", color="#9c27b0")
a.bar(x + w, gs, w, label="pupil vs GSR", color="#009688")
a.axhline(0, color="k", lw=0.8)
a.axhspan(-0.1, 0.1, color="#eeeeee", zorder=0)
a.set_ylim(-0.3, 0.3)
a.text(4.5, 0.11, "|r| < 0.1 = basically nothing", ha="right", fontsize=10)
a.set_xticks(x); a.set_xticklabels([m for m in Mall], fontsize=10)
a.set_ylabel("correlation r (pooled over held-out videos)")
a.set_title("Pupil response does not track arousal or GSR per video, for any cleaning", fontweight="bold")
a.legend(loc="lower left")
fig.tight_layout(); fig.savefig(OUT / "04_arousal_gsr.png", dpi=130); plt.close(fig)
print("ok")
