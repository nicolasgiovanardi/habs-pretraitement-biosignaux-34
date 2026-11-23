"""Summarise paired comparisons, retaining the evaluation scope in all outputs."""
import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _interval(numerator, denominator, draws):
    total = int(denominator.sum())
    estimate = 100 * numerator.sum() / total if total else np.nan
    den = denominator[draws].sum(1)
    num = numerator[draws].sum(1)
    samples = np.divide(100 * num, den, out=np.full(len(den), np.nan, float), where=den > 0)
    finite = samples[np.isfinite(samples)]
    ci = np.quantile(finite, [.025, .975]) if len(finite) else (np.nan, np.nan)
    return estimate, ci[0], ci[1]


def summarize(folder):
    folder = Path(folder)
    budgets = pd.read_csv(folder / "budgets.csv")
    injections = pd.read_csv(folder / "injections.csv")
    if "scope" not in budgets:  # Previously generated experiment tables.
        budgets["scope"] = "common_triples"
    keys = ["participant", "recording", "eye", "scope", "target"]
    assert not budgets.duplicated(keys + ["method"]).any()
    assert budgets.groupby(keys).method.nunique().eq(3).all()
    assert budgets.groupby(keys).feasible.nunique().eq(1).all()
    eligible = budgets[budgets.feasible]
    assert eligible.groupby(keys).retained.nunique().eq(1).all()
    curves, differences = [], []
    for (scope, target), group in eligible.groupby(["scope", "target"]):
        per = group.groupby(["participant", "method"])[
            ["covered_jump_episodes", "raw_jump_episodes"]].sum()
        covered = per.covered_jump_episodes.unstack()
        totals = per.raw_jump_episodes.unstack()
        assert totals.nunique(axis=1).eq(1).all()
        n = totals.curvature.to_numpy()
        rng = np.random.default_rng(42)
        draws = rng.integers(len(n), size=(4000, len(n)))
        for method in covered:
            k = covered[method].to_numpy()
            frac, lo, hi = _interval(k, n, draws)
            curves.append(dict(
                scope=scope, target=target, method=method,
                coverage_pct=frac, lo=lo, hi=hi,
                recording_eyes=len(group)//3, participants=len(n)))
            if method != "curvature":
                delta = covered.curvature.to_numpy()-k
                d, a, b = _interval(delta, n, draws)
                differences.append(dict(
                    scope=scope, target=target, competitor=method,
                    delta_pp=d, lo=a, hi=b))
    curves = pd.DataFrame(curves)
    for scope, frame in curves.groupby("scope"):
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for name, points in frame.groupby("method"):
            ax.plot(points.target, points.coverage_pct, marker="o", label=name)
            ax.fill_between(points.target, points.lo, points.hi, alpha=.12)
        ax.set(xlabel="Observed samples retained (%)",
               ylabel="Suspected jump episodes covered (%)",
               xticks=[97, 98, 99], title=f"Matched retention: {scope}")
        ax.legend()
        fig.tight_layout()
        name = "retention_curve.png" if scope == "common_triples" else f"retention_curve_{scope}.png"
        fig.savefig(folder / name, dpi=160)
        plt.close(fig)
    curves.to_csv(folder / "retention_curve.csv", index=False)
    pd.DataFrame(differences).to_csv(folder / "paired_differences.csv", index=False)

    if "context" not in injections:
        injections["context"] = "clean"
    totals = injections.groupby(["context", "kind", "method"]).sum(numeric_only=True)
    metrics = [
        ("detection_pct", "detected", "events"),
        ("peak_or_centre_lost_pct", "centre_lost", "events"),
        ("affected_rejected_pct", "affected_rejected", "affected_samples"),
        ("neighbour_lost_pct", "neighbour_lost", "neighbour_samples"),
    ]
    if "newly_detected" in totals:
        metrics += [
            ("new_detection_pct", "newly_detected", "events"),
            ("new_centre_lost_pct", "newly_centre_lost", "events"),
            ("new_affected_rejected_pct", "newly_affected_rejected", "affected_samples"),
            ("new_neighbour_lost_pct", "newly_neighbour_lost", "neighbour_samples"),
        ]
    for name, num, den in metrics:
        totals[name] = 100 * totals[num] / totals[den].replace(0, np.nan)
    totals.to_csv(folder / "injection_summary.csv")
    print(totals.filter(like="_pct").round(2).to_string())
    print(curves.round(2).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    summarize(parser.parse_args().folder)
