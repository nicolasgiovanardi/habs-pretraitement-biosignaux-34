"""Estimate trial-level feature and prediction mutual information.

Continuous feature / discrete target estimation follows Ross (2014), through
scikit-learn. Cyclic-label surrogates are descriptive reference distributions,
not calibrated hypothesis tests or a guarantee of unbiased estimation.
"""

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from threadpoolctl import threadpool_limits

from .config import DEFAULT_MI_FEATURES, InformationConfig


def rating_levels(values, config=InformationConfig()):
    """Fixed, not quantile-fitted bands: [1,3], (3,6], (6,9] by default."""
    values = np.asarray(values, dtype=float)
    if np.any(~np.isfinite(values)) or np.any((values < config.rating_min) | (values > config.rating_max)):
        raise ValueError("MI requires finite ratings within the configured scale")
    return np.digitize(values, config.cut_points, right=True)


def cyclic_label_surrogates(labels, config=InformationConfig()):
    """Rotate the chronological sequence, excluding zero and nearby shifts.

    A cyclic shift retains label counts and cyclic ordering. It does not make
    irregularly spaced trials independent or remove nonstationarity.
    """
    labels = np.asarray(labels)
    shifts = np.arange(config.min_shift_trials, len(labels) - config.min_shift_trials + 1)
    if len(shifts) > config.max_surrogates:
        shifts = np.sort(np.random.default_rng(config.seed).choice(
            shifts, config.max_surrogates, replace=False))
    return [(int(shift), np.roll(labels, shift)) for shift in shifts]


def _mi_bits(x, labels, neighbors, seed):
    """One marginal estimate per column, with constant columns exactly zero."""
    x = np.asarray(x, dtype=float)
    values = np.zeros(x.shape[1])
    variable = np.ptp(x, axis=0) > 0
    if variable.any():
        values[variable] = mutual_info_classif(
            x[:, variable], labels, discrete_features=False,
            n_neighbors=neighbors, random_state=seed,
        ) / np.log(2)
    return values


def _matched_complete_rows(table, variants, value_columns, expected_variants):
    """Use identical trial IDs and finite observations across every variant."""
    required = {"trial_id", "participant", "recording", "start_s", "target", *variants, *value_columns}
    missing = required - set(table)
    if missing:
        raise ValueError(f"MI inputs lack columns: {sorted(missing)}")
    if table.duplicated(["trial_id", *variants]).any():
        raise ValueError("Duplicate trial/variant rows in MI input")
    metadata = table.groupby("trial_id")[["participant", "recording", "start_s", "target"]].nunique(dropna=False)
    if (metadata > 1).any().any():
        raise ValueError("Trial metadata or target differs between MI variants")
    complete = np.isfinite(table[["target", "start_s", *value_columns]].to_numpy(dtype=float)).all(axis=1)
    candidates = table.loc[complete]
    counts = candidates.groupby("trial_id").size()
    keep = counts[counts == expected_variants].index
    return candidates[candidates.trial_id.isin(keep)].copy()


@threadpool_limits.wrap(limits=1)
def _information_tables(original, matched, variants, value_columns, config):
    # Thousands of tiny neighbour searches otherwise incur OpenMP overhead.
    results, audits = [], []
    group_columns = ["participant", "recording", *variants]
    groups = {key: frame for key, frame in matched.groupby(group_columns, sort=True)}
    for key, initial in original.groupby(group_columns, sort=True):
        metadata = dict(zip(group_columns, key, strict=True))
        frame = groups.get(key, matched.iloc[:0]).sort_values(["start_s", "trial_id"])
        audit = {**metadata, "candidate_trials": len(initial), "matched_complete_trials": len(frame)}
        reason = ""
        if len(frame) < config.min_trials:
            reason = "too_few_matched_complete_trials"
        labels = rating_levels(frame.target, config)
        classes, class_counts = np.unique(labels, return_counts=True)
        audit["class_counts"] = ";".join(f"{c}:{n}" for c, n in zip(classes, class_counts, strict=True))
        if not reason and len(classes) < 2:
            reason = "constant_target"
        if not reason and class_counts.min() < config.min_class_count:
            reason = "sparse_target_class"
        surrogates = cyclic_label_surrogates(labels, config)
        if not reason and not surrogates:
            reason = "no_admissible_label_shifts"
        audit["status"] = reason or "ok"
        audits.append(audit)
        if reason:
            continue
        x = frame[list(value_columns)].to_numpy(dtype=float)
        probabilities = class_counts / class_counts.sum()
        entropy = -np.sum(probabilities * np.log2(probabilities))
        for requested_k in config.neighbors:
            effective_k = min(requested_k, int(class_counts.min()) - 1)
            observed = _mi_bits(x, labels, effective_k, config.seed)
            null = np.array([_mi_bits(x, shifted, effective_k, config.seed)
                             for _, shifted in surrogates])
            for column, name in enumerate(value_columns):
                reference = null[:, column]
                null_mean = reference.mean()
                results.append({
                    **metadata, "feature": name, "n_trials": len(frame),
                    "requested_neighbors": requested_k, "effective_neighbors": effective_k,
                    "mi_bits": observed[column], "label_entropy_bits": entropy,
                    "surrogate_mean_bits": null_mean,
                    "surrogate_q025_bits": np.quantile(reference, 0.025),
                    "surrogate_q975_bits": np.quantile(reference, 0.975),
                    "excess_over_surrogate_bits": observed[column] - null_mean,
                    "n_surrogates": len(surrogates),
                    "constant_feature": bool(np.ptp(x[:, column]) == 0),
                    "estimate_exceeds_label_entropy": bool(observed[column] > entropy),
                })
    return pd.DataFrame(results), pd.DataFrame(audits)


def feature_information(features, pipelines, columns=DEFAULT_MI_FEATURES, config=InformationConfig()):
    """Descriptive marginal feature/arousal-band MI within each recording.

    No information estimates select features or tune the held-out decoder.
    The complete-case intersection is shared by all requested features and
    pipelines; there is no label-informed imputation or participant pooling.
    """
    if features.empty:
        return pd.DataFrame(), pd.DataFrame()
    if not pipelines or len(set(pipelines)) != len(pipelines) or not columns:
        raise ValueError("Need distinct pipelines and at least one feature")
    table = features[features.pipeline.isin(pipelines)].copy()
    matched = _matched_complete_rows(table, ("pipeline",), columns, len(pipelines))
    return _information_tables(table, matched, ("pipeline",), columns, config)


def prediction_information(predictions, config=InformationConfig()):
    """MI between strictly held-out model predictions and arousal bands.

    Restrict to common finite trials across all pipeline/model combinations.
    Surrogates rotate test labels against fixed held-out predictions; they do
    not retrain a model and are not an end-to-end significance test.
    """
    if predictions.empty:
        return pd.DataFrame(), pd.DataFrame()
    variants = ("pipeline", "feature_set")
    expected = len(predictions[list(variants)].drop_duplicates())
    matched = _matched_complete_rows(predictions, variants, ("prediction",), expected)
    return _information_tables(predictions, matched, variants, ("prediction",), config)
