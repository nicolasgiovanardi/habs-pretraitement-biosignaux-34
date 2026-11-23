"""Render blind review materials locally and score the two returned CSV files."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

LABELS = ["likely artefact","plausible signal","uncertain"]


def render_review(folder):
    traces = json.loads((folder/"review_traces.json").read_text())
    bundle = folder/"blinded_review"
    bundle.mkdir(exist_ok=True)
    for case, trace in traces.items():
        t,x,y = np.asarray(trace,float).T
        fig, ax = plt.subplots(figsize=(5.5,2.5))
        ax.plot(t,y,color="0.65",label="Fellow eye")
        ax.plot(t,x,color="#15558a",label="Target eye")
        ax.axvline(0,color="0.25",lw=.8,ls=":")
        ax.scatter([0],[x[np.argmin(abs(t))]],color="#15558a",s=20)
        ax.set(title=case,xlabel="Time from target (s)",ylabel="Pupil diameter (mm)")
        ax.legend(fontsize=8); fig.tight_layout()
        fig.savefig(bundle/f"{case}.png",dpi=100); plt.close(fig)
    intro = ("Rate the blue target sample at time zero using its raw trace and context. "
             "Use likely artefact for probable measurement disturbance, plausible signal for a "
             "credible measurement, or uncertain when the trace is ambiguous. Work independently. "
             "Record one label per case in your CSV and return the CSV to the study team.")
    for reviewer in ("A","B"):
        cases = pd.Series(sorted(traces)).sample(frac=1,random_state=ord(reviewer)).tolist()
        scores = pd.DataFrame(dict(case=cases,rating=""))
        with ZipFile(folder/f"reviewer_{reviewer}.zip","w",ZIP_DEFLATED) as z:
            z.writestr(f"ratings_{reviewer}.csv",scores.to_csv(index=False))
            html = "<!doctype html><meta charset=utf-8><title>Pupil review</title><h1>Pupil review</h1><p>"+intro+"</p>"
            for c in cases:
                z.write(bundle/f"{c}.png",f"plots/{c}.png")
                html += f'<img loading="lazy" src="plots/{c}.png" alt="{c}">'
            z.writestr("review.html",html)


def score(folder, ratings):
    key = pd.read_csv(folder/"private_review_key.csv")
    if key.case.isna().any() or key.case.duplicated().any():
        raise ValueError("Review key must contain distinct, nonempty case identifiers")
    for label, file in zip(("a","b"),ratings,strict=True):
        frame = pd.read_csv(file,keep_default_na=False)
        frame.rating = frame.rating.str.strip().str.lower()
        if (frame.case.isna().any() or frame.case.duplicated().any()
                or set(frame.case)!=set(key.case) or not frame.rating.isin(LABELS).all()):
            raise ValueError("Every case needs one allowed rating from each reviewer")
        key = key.merge(frame[["case","rating"]].rename(columns={"rating":label}),validate="one_to_one")
    print("Exact agreement:", (key.a==key.b).mean(), "Cohen kappa:",
          cohen_kappa_score(key.a,key.b,labels=LABELS))
    print(pd.crosstab(key.a,key.b))
    names = {0:"neither",1:"size only",2:"curvature only",3:"both"}
    votes = key.melt(id_vars="group",value_vars=["a","b"],value_name="label")
    fractions = pd.crosstab(votes.group.map(names),votes.label,normalize="index")
    print(fractions.to_string())
    fractions.to_csv(folder/"review_rating_fractions.csv")
    # Agreement is not ground truth; nonmatching or uncertain votes stay unadjudicated.
    key["consensus"] = np.where(key.a.eq(key.b), key.a, "disagreement")
    key["adjudicated"] = key.consensus.isin(["likely artefact", "plausible signal"])
    key["curvature_rejects"] = key.group.isin([2, 3])
    key["size_rejects"] = key.group.isin([1, 3])
    key.to_csv(folder/"review_consensus.csv", index=False)

    rows = []
    for method, column in (("curvature", "curvature_rejects"), ("size", "size_rejects")):
        selected = key[key[column]]
        adjudicated = selected[selected.adjudicated]
        rows.append({
            "method": method,
            "reviewed_selected": len(selected),
            "adjudicated_selected": len(adjudicated),
            "uncertain_or_disagreement": len(selected) - len(adjudicated),
            "likely_artefact_fraction_of_adjudicated": (
                adjudicated.consensus.eq("likely artefact").mean()
                if len(adjudicated) else np.nan),
        })
    pd.DataFrame(rows).to_csv(folder/"review_method_descriptives.csv", index=False)
    print("Reviewer consensus is descriptive for a stratified panel; it is not population precision.")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("folder",type=Path)
    parser.add_argument("--ratings",nargs=2,type=Path)
    args=parser.parse_args()
    if args.ratings:
        score(args.folder,args.ratings)
    else:
        render_review(args.folder)
