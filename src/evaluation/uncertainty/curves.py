"""Condition-wise participant aggregation and simultaneous paired inference."""
import numpy as np
import pandas as pd
from src.evaluation.uncertainty.inference import holm, mean_test, point_interval, simultaneous_band


def ratio_people(frame, keys, ratios, averages=()):
    """Pool valid counts within participant; undefined denominators stay missing."""
    groups = ["participant",*keys]
    result = frame[groups].drop_duplicates().set_index(groups)
    for metric,(num,den,scale) in ratios.items():
        valid = (np.isfinite(frame[num]) & np.isfinite(frame[den]) & (frame[den]>0))
        sums = frame.loc[valid].groupby(groups)[[num,den]].sum()
        result[metric] = scale*sums[num]/sums[den]
    for metric in averages:
        result[metric] = frame.groupby(groups)[metric].mean()
    return result.reset_index()


def condition_label(row, keys):
    return "|".join(f"{k}={row[k]}" for k in keys)


def curve_table(people, keys, metrics, family, rng, repeats, references=None):
    """Pointwise intervals plus simultaneous bands for levels and paired contrasts."""
    people = people.copy()
    label_column = "__condition_label"
    people[label_column] = [condition_label(r,keys) for r in people.to_dict("records")]
    if people.duplicated(["participant",label_column]).any():
        raise ValueError(f"Duplicate participant-condition rows: {family}")
    conditions = {condition_label(r,keys):r for r in people[keys].drop_duplicates().to_dict("records")}
    rows, contrasts = [], []
    # Marginal bootstrap draws can be reused by sample size. The complete-case
    # simultaneous bands still resample aligned participant rows together.
    # Keep the cache bounded for families with varying missingness.
    weight_cache = {}
    def point(values):
        x = np.asarray(values, float)
        x = x[np.isfinite(x)]
        n = len(x)
        if n < 2 or np.ptp(x) == 0:
            return point_interval(x,rng,repeats)
        if n not in weight_cache:
            if len(weight_cache) >= 4:
                del weight_cache[next(iter(weight_cache))]
            weight_cache[n] = rng.multinomial(n,np.full(n,1/n),size=repeats).astype(float)
        return point_interval(x,rng,repeats,weights=weight_cache[n])
    for metric in metrics:
        wide = people.pivot(index="participant",columns=label_column,values=metric).sort_index()
        band = simultaneous_band(wide,rng,repeats)
        for c in wide.columns:
            rows.append(dict(family=family,metric=metric,condition=c,
                             **point(wide[c]),**band[c]))
        if references is None:
            continue
        delta = {}
        for c, info in conditions.items():
            ref = references(info)
            if ref is None:
                continue
            label = condition_label(ref,keys)
            if c != label and label in wide:
                delta[c+" vs "+label] = wide[c]-wide[label]
        if not delta:
            continue
        paired = pd.DataFrame(delta,index=wide.index)
        bands = simultaneous_band(paired,rng,repeats)
        batch = []
        for c in paired:
            batch.append(dict(family=family,metric=metric,contrast=c,
                              **point(paired[c]),**bands[c],
                              p_raw=mean_test(paired[c])["p"]))
        for r,p in zip(batch,holm([r["p_raw"] for r in batch]),strict=True):
            r["p_holm"] = p
        contrasts.extend(batch)
    return rows,contrasts


def fixed_reference(key, value):
    return lambda row: dict(row,**{key:value})
