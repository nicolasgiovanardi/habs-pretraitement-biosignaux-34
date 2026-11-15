"""
Make the plots from a finished run (run this on your own computer, not in the job).

    python -m pupil_checks.make_plots --results ./out/pupil_checks

Reads per_method.csv, per_person.csv, summary.csv, artefact_timing.csv from the results folder
and writes methods_compared.png, per_person_checks.png and artefact_timing.png next to them.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

METHODS = ["raw", "standard", "gaze_linear", "ours_U", "ours_U_down", "ours_full", "shared_U", "shared_U_down"]
METRICS = [("geometry_left", "lower"), ("lr_agreement", "higher"), ("noise", "lower"),
           ("data_kept", "higher"), ("onset_response", "higher")]


def methods_plot(S, summ, out):
    n = S.participant.nunique()
    fig, ax = plt.subplots(2, 3, figsize=(21, 11))
    ax = ax.ravel()
    for a, (k, d) in zip(ax, METRICS):
        for i, m in enumerate(METHODS):
            v = S[S.method == m][k].dropna().to_numpy()
            a.violinplot(v, positions=[i], widths=0.7, showextrema=False) if len(v) > 3 else None
            a.hlines(np.median(v) if len(v) else np.nan, i - 0.3, i + 0.3, color="k", lw=2.5)
        a.set_xticks(range(len(METHODS)))
        a.set_xticklabels([m.replace("_", "\n") for m in METHODS], fontsize=9)
        lo, hi = S[k].quantile([0.01, 0.99])
        a.set_ylim(lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo))
        a.set_title(f"{k}  ({d} = better)\nblack line = median across people")
    a = ax[5]
    s = summ.set_index("method").reindex(METHODS)
    x = np.arange(len(METHODS)); w = 0.27
    a.bar(x - w, s["arousal_r"], w, label="pupil vs arousal", color="#e91e63")
    a.bar(x, s["arousal_r_after_crowd_brightness"], w, label="pupil vs arousal, crowd brightness removed", color="#9c27b0")
    a.bar(x + w, s["gsr_r"], w, label="pupil vs GSR", color="#009688")
    a.axhline(0, color="k", lw=0.8)
    a.set_xticks(x); a.set_xticklabels([m.replace("_", "\n") for m in METHODS], fontsize=9)
    a.set_title(f"Per-video links, pooled ({int(s['n_videos'].max())} videos)")
    a.legend(fontsize=8)
    fig.suptitle(f"All cleaning ideas compared on held-out data ({n} participants)", fontsize=16, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def person_plot(P, out):
    P = P[P.status == "ok"]
    panels = [("valid_video_pct", "% valid pupil (video)", 80),
              ("lr_level_r", "left-right agreement r", None),
              ("eye_distance_mm", "eye distance (mm)", None),
              ("ruler_gap_ratio", "L-R gap when eye distance is off (x)", 1),
              ("looking_down_pct", "% time looking far down", None),
              ("peak_s_eyes_LR", "eye L/R movement peak (s after marker)", 5)]
    fig, ax = plt.subplots(2, 3, figsize=(20, 10))
    for a, (c, title, ref) in zip(ax.ravel(), panels):
        if c not in P:
            a.set_visible(False)
            continue
        v = P[c].dropna()
        a.hist(v, bins=40, color="#3f51b5", alpha=0.8)
        if ref is not None:
            a.axvline(ref, color="r", ls="--")
        a.axvline(v.median(), color="k", lw=2)
        a.set_title(f"{title}\nmedian {v.median():.2f}, n={len(v)}")
    fig.suptitle(f"Per-person checks ({len(P)} participants)", fontsize=16, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


TIMING_PANELS = [("eyes_LR", "Move eyes left/right"), ("eyes_UD", "Move eyes up/down"),
                 ("turn_head", "Turn head left/right"), ("tilt_head", "Tilt head up/down")]


def timing_plot(A, out):
    """When each instructed movement happens, against the window the markers give."""
    fig, ax = plt.subplots(1, 4, figsize=(20, 5), sharey=True)
    for a, (name, title) in zip(ax, TIMING_PANELS):
        d = A[A.action == name]
        q = d.groupby("second").share.quantile([.25, .5, .75]).unstack() * 100
        a.axvspan(0, 5, color="#e3e2de", lw=0)
        if len(q):
            x = q.index + 0.5   # middle of each second
            a.fill_between(x, q[.25], q[.75], color="#2166ac", alpha=0.2, lw=0)
            a.plot(x, q[.5], color="#2166ac", lw=2)
        a.set_title(f"{title}  (n={d.participant.nunique()})", fontsize=12, fontweight="bold")
        a.set_xlabel("seconds after the start marker")
        a.set_xlim(-5, 20)
        a.spines[["top", "right"]].set_visible(False)
    top = ax[0].get_ylim()[1]
    for a in ax:
        a.text(2.5, top * 0.97, "marked\nwindow", ha="center", va="top", fontsize=9, color="#555555")
    ax[0].set_ylabel("% of the movement in each second\n(line = median person, band = middle half)")
    fig.suptitle("When the instructed movements happen, against the window the markers give", fontsize=15, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, required=True)
    r = ap.parse_args().results
    S = pd.read_csv(r / "per_method.csv")
    methods_plot(S, pd.read_csv(r / "summary.csv"), r / "methods_compared.png")
    person_plot(pd.read_csv(r / "per_person.csv"), r / "per_person_checks.png")
    print("saved", r / "methods_compared.png", "and", r / "per_person_checks.png")
    if (r / "artefact_timing.csv").exists():
        timing_plot(pd.read_csv(r / "artefact_timing.csv"), r / "artefact_timing.png")
        print("saved", r / "artefact_timing.png")
