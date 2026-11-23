"""Prepare a stratified blinded sample. Store source keys separately from traces."""
import json
import numpy as np
import pandas as pd


def review_candidates(rec, eye, masks, rng):
    t = rec.samples.time_s.to_numpy()
    x = rec.samples[f"pupildiameter_{eye}"].to_numpy()
    other = "right" if eye == "left" else "left"
    y = rec.samples[f"pupildiameter_{other}"].to_numpy()
    width = max(2, round(1 / np.median(np.diff(t))))
    index = np.arange(len(x))
    eligible = np.isfinite(x) & (index >= width) & (index < len(x)-width)
    strata = 2*masks["mask_curvature"].astype(int) + masks["mask_size_zscore"]
    rows = []
    for group in range(4):
        choices = np.flatnonzero(eligible & (strata == group))
        if not len(choices):
            continue
        c = int(rng.choice(choices))
        s = slice(c-width, c+width+1)
        traces = pd.DataFrame(dict(seconds=t[s]-t[c], target=x[s], fellow=y[s]))
        rows.append(dict(participant=rec.participant, recording=rec.path.stem, eye=eye,
                         group=group, centre=c, population=len(choices),
                         retained=int((np.isfinite(x) & ~masks["mask_curvature"]).sum()),
                         observed=int(np.isfinite(x).sum()), trace=traces.to_json(orient="values")))
    return rows


def prepare_review(rows, out, seed):
    rng = np.random.default_rng(seed)
    data = pd.DataFrame(rows)
    counts = data.drop_duplicates(["recording","eye"]).groupby("participant")[["retained","observed"]].sum()
    low = set(counts.index[counts.retained < 0.95*counts.observed])
    selected = []
    for group, pool in data.groupby("group"):
        people = sorted(set(pool.participant))
        high_loss = sorted(set(people) & low)
        priority = list(rng.choice(high_loss, min(5,len(high_loss)), replace=False))
        rest = sorted(set(people)-set(priority))
        people = priority + list(rng.choice(rest, min(50-len(priority),len(rest)), replace=False))
        for person in people:
            choices = pool[pool.participant.eq(person)]
            i = rng.choice(choices.index, p=choices.population/choices.population.sum())
            selected.append(choices.loc[i].to_dict())
    rng.shuffle(selected)
    traces = {}
    for i, row in enumerate(selected, 1):
        row["case"] = f"W{i:03d}"
        traces[row["case"]] = json.loads(row.pop("trace"))
    (out/"review_traces.json").write_text(json.dumps(traces, separators=(",",":")))
    pd.DataFrame(selected).to_csv(out/"private_review_key.csv",index=False)
