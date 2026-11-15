"""Score aligned held-out predictions; model fitting/splits belong upstream.

Related papers (interpretation, not a published prediction protocol):
- Pan et al. (2024), The effects of emotional arousal on pupil size depend on
  luminance: https://doi.org/10.1038/s41598-024-70895-5
  Motivates luminance control before interpreting emotional prediction scores.
- Mathôt & Vilotijević (2023), Methods in cognitive pupillometry: Design,
  preprocessing, and statistical analysis: https://doi.org/10.3758/s13428-022-01957-7
  Motivates careful experimental design and interpretation of pupil responses.

MAE/RMSE, Spearman correlation, balanced accuracy and macro F1 are general
metrics from sklearn/SciPy. Delta MAE and the optional video-only comparison
are our evaluation choices, not metrics validated by these papers as proof of
preprocessing quality. Callers must provide aligned held-out predictions,
prevent participant/video leakage, and address luminance; this module does
not train models, enforce splits, or remove luminance effects.
"""

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import (balanced_accuracy_score, f1_score,
                             mean_absolute_error, root_mean_squared_error)


def regression_scores(target, predictions, raw_predictions, video_predictions=None):
    """Positive delta_mae = raw MAE minus processed MAE (improvement).

    Supply predictions on exactly the same held-out trials in the same order,
    separately for valence and arousal. Missing predictions raise, never drop.
    """
    y, pred, raw = (np.asarray(x, dtype=float) for x in (target, predictions, raw_predictions))
    if y.ndim != 1 or len(y) < 2 or pred.shape != y.shape or raw.shape != y.shape:
        raise ValueError("Need matching prediction vectors for at least two held-out trials")
    mae = mean_absolute_error(y, pred)
    correlation_defined = np.ptp(y) > 0 and np.ptp(pred) > 0
    scores = {"n_trials": len(y), "mae": mae, "rmse": root_mean_squared_error(y, pred),
              "raw_mae": mean_absolute_error(y, raw),
              "delta_mae": mean_absolute_error(y, raw) - mae,
              "spearman_r": spearmanr(y, pred).statistic if correlation_defined else np.nan,
              "status": "ok" if correlation_defined else "undefined_correlation"}
    if video_predictions is not None:
        video = np.asarray(video_predictions, dtype=float)
        if video.shape != y.shape:
            raise ValueError("Video-only predictions must match the same held-out trials")
        scores["video_only_mae"] = mean_absolute_error(y, video)
        scores["delta_mae_vs_video"] = scores["video_only_mae"] - mae
    return scores


def classification_scores(target, predictions):
    """Require at least two true classes; macro F1 includes all true/predicted classes."""
    y, pred = np.asarray(target), np.asarray(predictions)
    if y.ndim != 1 or y.shape != pred.shape or len(np.unique(y)) < 2:
        raise ValueError("Need aligned held-out labels with at least two true classes")
    if any(value is None or value != value for value in [*y, *pred]):
        raise ValueError("Classification labels must not be missing")
    return {"n_trials": len(y), "balanced_accuracy": balanced_accuracy_score(y, pred),
            "macro_f1": f1_score(y, pred, average="macro", zero_division=0)}
