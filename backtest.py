"""
Model training and walk-forward (expanding-window) validation.

Walk-forward validation trains on all data up to a point in time, tests on
the next block of unseen days, then slides the window forward -- this
avoids the look-ahead bias of a single random train/test split, which is
critical for time series and is what the resume bullet refers to.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.metrics import precision_score, recall_score, roc_auc_score, f1_score, confusion_matrix

logger = logging.getLogger(__name__)

try:
    from xgboost import XGBClassifier
    _BACKEND = "xgboost"
except ImportError:
    from sklearn.ensemble import HistGradientBoostingClassifier
    _BACKEND = "sklearn_hgb"
    logger.warning(
        "xgboost is not installed in this environment -- falling back to "
        "sklearn's HistGradientBoostingClassifier so the pipeline still "
        "runs end to end. Install xgboost (see requirements.txt) to use "
        "the model the project is actually built around."
    )


def make_model(params: dict):
    if _BACKEND == "xgboost":
        return XGBClassifier(**params)
    # Map the XGB-style params onto the sklearn fallback as best we can.
    return HistGradientBoostingClassifier(
        max_iter=params.get("n_estimators", 300),
        max_depth=params.get("max_depth", 4),
        learning_rate=params.get("learning_rate", 0.05),
        l2_regularization=params.get("reg_lambda", 1.0),
        random_state=params.get("random_state", 42),
    )


@dataclass
class FoldResult:
    fold: int
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    y_true: np.ndarray
    y_prob: np.ndarray
    fwd_return: np.ndarray
    feature_importance: pd.Series = field(default=None)


def walk_forward_validate(
    df: pd.DataFrame,
    feature_cols: list[str],
    params: dict,
    min_train_size: int,
    test_window: int,
    step_size: int,
) -> list[FoldResult]:
    X = df[feature_cols].values
    y = df["target"].values
    fwd_ret = df["fwd_return"].values
    dates = df.index

    results = []
    fold = 0
    start = min_train_size
    n = len(df)

    while start + test_window <= n:
        train_idx = slice(0, start)
        test_idx = slice(start, start + test_window)

        X_train, y_train = X[train_idx], y[train_idx]
        X_test, y_test = X[test_idx], y[test_idx]

        model = make_model(params)
        model.fit(X_train, y_train)
        y_prob = model.predict_proba(X_test)[:, 1]

        importances = getattr(model, "feature_importances_", None)
        if importances is None:
            # sklearn's HistGradientBoostingClassifier (offline fallback
            # backend) doesn't expose native feature_importances_ --
            # use permutation importance on the test fold instead.
            from sklearn.inspection import permutation_importance
            perm = permutation_importance(model, X_test, y_test, n_repeats=5,
                                           random_state=42, scoring="roc_auc", n_jobs=-1)
            importances = perm.importances_mean
        importance_series = (
            pd.Series(importances, index=feature_cols).sort_values(ascending=False)
            if importances is not None else None
        )

        results.append(FoldResult(
            fold=fold,
            test_start=dates[test_idx][0],
            test_end=dates[test_idx][-1],
            y_true=y_test,
            y_prob=y_prob,
            fwd_return=fwd_ret[test_idx],
            feature_importance=importance_series,
        ))

        fold += 1
        start += step_size

    logger.info(f"Walk-forward validation complete: {fold} folds, backend={_BACKEND}")
    return results


def aggregate_metrics(fold_results: list[FoldResult], threshold: float) -> dict:
    y_true = np.concatenate([f.y_true for f in fold_results])
    y_prob = np.concatenate([f.y_prob for f in fold_results])
    y_pred = (y_prob >= threshold).astype(int)

    metrics = {
        "n_predictions": len(y_true),
        "n_folds": len(fold_results),
        "positive_rate_actual": float(y_true.mean()),
        "positive_rate_predicted": float(y_pred.mean()),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "decision_threshold": threshold,
        "model_backend": _BACKEND,
    }
    return metrics


def average_feature_importance(fold_results: list[FoldResult]) -> pd.Series:
    valid = [f.feature_importance for f in fold_results if f.feature_importance is not None]
    if not valid:
        return pd.Series(dtype=float)
    combined = pd.concat(valid, axis=1)
    return combined.mean(axis=1).sort_values(ascending=False)
