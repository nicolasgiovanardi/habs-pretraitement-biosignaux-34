"""Generate a synthetic example with the actual two-stage CLEAR implementation."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.pupillometry.clear import clean_eye
from src.pupillometry.config import CLEAR_METHOD, REFERENCE_CONFIG

def main():
    t = np.arange(1000) / 200
    signal = 4 + 0.25 * np.exp(-((t - 3.7) / 0.55)**2) + 0.06 * np.sin(2*np.pi*0.6*t)
    raw = signal.copy()
    raw[(t >= 1.15) & (t < 1.28)] = 0
    spikes = np.array([420, 570, 800])
    raw[spikes] += [0.65, -0.55, 0.6]
    _, first, _ = clean_eye(t, raw, "mask_only", REFERENCE_CONFIG)
    clean, final, _ = clean_eye(t, raw, CLEAR_METHOD, REFERENCE_CONFIG)
    second = final & ~first
    assert np.array_equal(clean[~final], raw[~final])
    assert np.isnan(clean[final]).all()
    assert final[spikes].all()
    plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 1, figsize=(7.8, 3.65), sharex=True, layout="constrained")
    ax = axes[0]
    ax.plot(t, raw, color="#64748b", lw=1.1, label="Raw pupil")
    ax.scatter(t[first], raw[first], s=10, color="#c66b26", zorder=3, label="Stage 1 rejection")
    ax.scatter(t[second], raw[second], s=13, marker="x", color="#006b77", zorder=4, label="Stage 2 rejection")
    ax.set(ylabel="Raw (mm)", ylim=(-0.25, 4.95))
    ax.legend(loc="lower right", ncol=3, frameon=False, fontsize=9)
    ax = axes[1]
    ax.plot(t, clean, color="#006b77", lw=1.4, marker=".", markersize=1.4)
    ax.set(xlabel="Time (s)", ylabel="Cleaned (mm)", ylim=(3.88, 4.36), xlim=(0, 5))
    for a in axes:
        a.grid(alpha=.16)
    dest = Path(__file__).resolve().parent / "figures" / "clear_example.pdf"
    fig.savefig(dest, bbox_inches="tight", pad_inches=.04)
    plt.close(fig)
    print(f"Synthetic example: {len(t)} samples, {first.sum()} stage-1 rejections, {second.sum()} stage-2 rejections. Accepted values verified unchanged.")

if __name__ == "__main__":
    main()
