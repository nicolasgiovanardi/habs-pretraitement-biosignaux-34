"""Summarise paired outcomes; bootstrap participant IDs with replacement."""
import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def summarize(folder):
    budgets = pd.read_csv(folder / "budgets.csv")
    injections = pd.read_csv(folder / "injections.csv")
    keys = ["participant", "recording", "eye", "target"]
    assert not budgets.duplicated(keys + ["method"]).any()
    assert budgets.groupby(keys).method.nunique().eq(3).all()
    assert budgets.groupby(keys).feasible.nunique().eq(1).all()
    eligible = budgets[budgets.feasible]
    assert eligible.groupby(keys).retained.nunique().eq(1).all()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    curves, differences = [], []
    for target, group in eligible.groupby("target"):
        per = group.groupby(["participant","method"])[["covered_jump_episodes","raw_jump_episodes"]].sum()
        covered = per.covered_jump_episodes.unstack()
        totals = per.raw_jump_episodes.unstack()
        assert totals.nunique(axis=1).eq(1).all()
        n = totals.curvature.to_numpy()
        rng = np.random.default_rng(42)
        draws = rng.integers(len(n),size=(4000,len(n)))
        for method in covered:
            k = covered[method].to_numpy()
            frac = 100*k.sum()/n.sum()
            lo, hi = np.quantile(100*k[draws].sum(1)/n[draws].sum(1),[.025,.975])
            curves.append(dict(target=target,method=method,coverage_pct=frac,lo=lo,hi=hi,
                               recording_eyes=len(group)//3, participants=len(n)))
            if method != "curvature":
                delta = covered.curvature.to_numpy()-k
                ci = np.quantile(100*delta[draws].sum(1)/n[draws].sum(1),[.025,.975])
                differences.append(dict(target=target,competitor=method,delta_pp=100*delta.sum()/n.sum(),
                                        lo=ci[0],hi=ci[1]))
    curves = pd.DataFrame(curves)
    for name, points in curves.groupby("method"):
        ax.plot(points.target,points.coverage_pct,marker="o",label=name)
        ax.fill_between(points.target,points.lo,points.hi,alpha=.12)
    ax.set(xlabel="Observed samples retained (%)", ylabel="Suspected jump episodes covered (%)",
           xticks=[97,98,99], title="Matched retention on eligible recording-eyes")
    ax.legend(); fig.tight_layout(); fig.savefig(folder/"retention_curve.png",dpi=160); plt.close(fig)
    curves.to_csv(folder/"retention_curve.csv",index=False)
    pd.DataFrame(differences).to_csv(folder/"paired_differences.csv",index=False)
    totals = injections.groupby(["kind","method"]).sum(numeric_only=True)
    for out, num, den in [("detection_pct","detected","events"),("peak_or_centre_lost_pct","centre_lost","events"),
                          ("affected_rejected_pct","affected_rejected","affected_samples"),
                          ("neighbour_lost_pct","neighbour_lost","neighbour_samples")]:
        totals[out] = 100*totals[num]/totals[den]
    totals.to_csv(folder/"injection_summary.csv")
    print(totals.filter(like="_pct").round(2).to_string())
    print(curves.round(2).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder",type=Path)
    summarize(parser.parse_args().folder)
