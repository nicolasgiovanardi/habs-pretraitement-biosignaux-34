"""Evaluate arousal decoding with participant and video separation."""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import PIPELINES


def evaluate_decodability(features, pipelines=PIPELINES, min_train=8, permutations=20, seed=42):
    """Fixed Ridge model, held-out participants, with shared videos purged.

    Compare pipelines on the intersection of eligible trials. All imputation
    and scaling are fitted to the training fold. Permutation controls shuffle
    only training labels, within each training participant; they are descriptive
    controls, not an inferential permutation test.
    """
    if features.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), features.copy()
    counts = features.groupby("trial_id").pipeline.nunique()
    common_ids = counts[counts == len(pipelines)].index
    common = features[features.trial_id.isin(common_ids)].copy()
    if common.participant.nunique() < 2:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), common
    scores, predictions, audit = [], [], []
    feature_sets = {"pupil": [c for c in common if c.startswith("pupil_")],
                    "geometry": [c for c in common if c.startswith("geometry_")],
                    "quality_only": [c for c in common if c.startswith("quality_")]}
    feature_sets["pupil_and_geometry"] = feature_sets["pupil"] + feature_sets["geometry"]
    feature_sets["mean_baseline"] = []
    for pipeline in pipelines:
        table = common[common.pipeline == pipeline].sort_values("trial_id").reset_index(drop=True)
        for held_out in sorted(table.participant.unique()):
            test = table[table.participant == held_out]
            candidates = table[table.participant != held_out]
            train = candidates[~candidates.video.isin(test.video)]
            status = "ok" if len(train) >= min_train and len(test) >= 3 else "too_few_trials_after_video_purge"
            audit.append({"pipeline": pipeline, "held_out_participant": held_out,
                          "train_trials": len(train), "test_trials": len(test),
                          "purged_shared_video_trials": len(candidates) - len(train), "status": status})
            if status != "ok":
                continue
            assert set(train.participant).isdisjoint(test.participant)
            assert set(train.video).isdisjoint(test.video)
            y_train, y_test = train.target.to_numpy(dtype=float), test.target.to_numpy(dtype=float)
            for name, cols in feature_sets.items():
                def model():
                    return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                                         StandardScaler(), Ridge(alpha=10.0))
                x_train = train[cols].to_numpy(dtype=float) if cols else np.zeros((len(train), 1))
                x_test = test[cols].to_numpy(dtype=float) if cols else np.zeros((len(test), 1))
                estimator = model() if cols else DummyRegressor(strategy="mean")
                estimator.fit(x_train, y_train)
                predicted = estimator.predict(x_test)
                rho = (spearmanr(y_test, predicted).statistic
                       if np.std(y_test) > 0 and np.std(predicted) > 1e-12 else np.nan)
                null_mae = []
                if cols:
                    rng = np.random.default_rng(seed)
                    train_groups = train.participant.to_numpy()
                    for _ in range(permutations):
                        shuffled = y_train.copy()
                        for group in np.unique(train_groups):
                            ix = np.flatnonzero(train_groups == group)
                            shuffled[ix] = rng.permutation(shuffled[ix])
                        shuffled_model = model().fit(x_train, shuffled)
                        null_mae.append(mean_absolute_error(y_test, shuffled_model.predict(x_test)))
                metadata = {"pipeline": pipeline, "feature_set": name, "held_out_participant": held_out}
                scores.append({**metadata, "n_train": len(train), "n_test": len(test),
                               "mae": mean_absolute_error(y_test, predicted),
                               "r2": r2_score(y_test, predicted), "spearman_rho": rho,
                               "shuffled_train_mae_median": np.median(null_mae) if null_mae else np.nan})
                predictions.extend({**metadata, "participant": held_out,
                                    "trial_id": trial["trial_id"], "video": trial["video"],
                                    "recording": trial.get("recording"),
                                    "start_s": trial.get("start_s"),
                                    "target": actual, "prediction": pred}
                                   for trial, actual, pred in
                                   zip(test.to_dict("records"), y_test, predicted, strict=True))
    return pd.DataFrame(scores), pd.DataFrame(predictions), pd.DataFrame(audit), common
