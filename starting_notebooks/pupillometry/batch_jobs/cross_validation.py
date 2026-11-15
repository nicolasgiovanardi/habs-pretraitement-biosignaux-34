"""Identical grouped folds for raw/masking; no fitting on held-out trials.

GroupKFold: https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupKFold.html
Participant and video generalization are evaluated separately, not jointly.
Fixed Ridge alpha=1 avoids selecting hyperparameters using held-out outcomes.
"""

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..config import PIPELINES
from ..data.features import FEATURES, KEYS
from ..evaluation.signal_decodability import regression_scores


def grouped_predictions(data, n_splits=5):
    if not isinstance(n_splits, int) or n_splits < 2:
        raise ValueError("Cross-validation requires at least two folds")
    eligible = data[data.exclusion.eq("")]
    paired = {p: eligible[eligible.pipeline.eq(p)].sort_values(KEYS).reset_index(drop=True) for p in PIPELINES}
    raw = paired["raw"]
    if len(raw) < 2:
        raise ValueError("Need at least two commonly eligible labeled video trials")
    if not all(raw[KEYS].equals(frame[KEYS]) for frame in paired.values()):
        raise ValueError("All pipelines must have identical trial keys")
    results = []
    for protocol, group in (("participant", "participant"), ("video", "video")):
        groups = raw[group]
        if groups.nunique() < 2:
            raise ValueError(f"Need at least two distinct {group} groups")
        folds = list(GroupKFold(n_splits=min(n_splits, groups.nunique())).split(raw, groups=groups))
        fold_id = np.empty(len(raw), dtype=int)
        for fold, (_, test) in enumerate(folds):
            fold_id[test] = fold
        for target in ("rating_arousal", "rating_valence"):
            y = raw[target].to_numpy(dtype=float)
            row = raw[KEYS + ["video", "recording"]].copy()
            row = row.assign(protocol=protocol, fold=fold_id, target=target, actual=y)
            for pipeline, frame in paired.items():
                model = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                                      StandardScaler(), Ridge(alpha=1.0))
                row[f"prediction_{pipeline}"] = cross_val_predict(model, frame[list(FEATURES)], y, cv=folds)
            row["prediction_mean"] = cross_val_predict(DummyRegressor(strategy="mean"),
                                                       np.zeros((len(y), 1)), y, cv=folds)
            results.append(row)
    return pd.concat(results, ignore_index=True)


def decoding_scores(predictions):
    rows = []
    for (protocol, target), data in predictions.groupby(["protocol", "target"]):
        subsets = [("pooled", data), *[(str(f), d) for f, d in data.groupby("fold")]]
        for fold, frame in subsets:
            for pipeline in (*PIPELINES, "mean"):
                if len(frame) < 2:
                    rows.append({"protocol": protocol, "target": target, "fold": fold,
                                 "pipeline": pipeline, "n_trials": len(frame), "status": "too_few_trials"})
                    continue
                scores = regression_scores(frame.actual, frame[f"prediction_{pipeline}"], frame.prediction_raw)
                scores["delta_mae_vs_mean"] = (np.abs(frame.actual - frame.prediction_mean).mean() - scores["mae"])
                rows.append({"protocol": protocol, "target": target, "fold": fold,
                             "pipeline": pipeline, **scores})
    return pd.DataFrame(rows)
