"""Regression training branch — RuleKit only."""
from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd
from rulekit.regression import RuleRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import RepeatedKFold

from pipeline.ml_classification import CV_MAX_FOLDS, CV_RANDOM_STATE, CV_REPEATS
from pipeline.ml_preprocessing import _apply_median_imputer, _fit_median_imputer
from pipeline.ml_rules import _count_rule_features, _extract_rules

logger = logging.getLogger(__name__)

_MIN_ROWS_FOR_CV = 4


def _run_cross_validation_regression(X: pd.DataFrame, y: pd.Series, n_splits: int = CV_MAX_FOLDS) -> dict:
    """Repeated K-fold CV for the RuleKit regressor.

    Imputation is fitted on each training fold only. Every fold also scores a
    trivial baseline that always predicts the training-fold mean, so the UI can
    show whether the model beats "predict the average" (CV R² > 0).
    """
    n_folds = min(n_splits, len(X))
    empty = {"cv_mse": None, "cv_std": None, "cv_mae": None, "cv_r2": None,
             "cv_baseline_mse": None, "n_folds": n_folds}
    if len(X) < _MIN_ROWS_FOR_CV or n_folds < 2:
        return {**empty, "note": "Too few samples for regression cross-validation"}

    splitter = RepeatedKFold(n_splits=n_folds, n_repeats=CV_REPEATS, random_state=CV_RANDOM_STATE)
    fold_mse, fold_mae, fold_base = [], [], []
    for train_idx, val_idx in splitter.split(X):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
        medians = _fit_median_imputer(X_train)
        X_train = _apply_median_imputer(X_train, medians)
        X_val = _apply_median_imputer(X_val, medians)

        model = RuleRegressor()
        model.fit(X_train, y_train)
        pred = np.asarray(model.predict(X_val), dtype=float)
        fold_mse.append(float(mean_squared_error(y_val, pred)))
        fold_mae.append(float(mean_absolute_error(y_val, pred)))
        fold_base.append(float(np.mean((y_val.to_numpy(dtype=float) - float(y_train.mean())) ** 2)))

    cv_mse = float(np.mean(fold_mse))
    baseline_mse = float(np.mean(fold_base))
    return {
        "cv_mse": round(cv_mse, 6),
        "cv_std": round(float(np.std(fold_mse, ddof=1)) if len(fold_mse) > 1 else 0.0, 6),
        "cv_mae": round(float(np.mean(fold_mae)), 6),
        # Out-of-sample R² relative to the mean predictor (can be negative).
        "cv_r2": round(1.0 - cv_mse / baseline_mse, 6) if baseline_mse > 0 else None,
        "cv_baseline_mse": round(baseline_mse, 6),
        "n_folds": n_folds,
        "n_repeats": CV_REPEATS,
    }


def _train_regression_branch(pipeline, X, y_raw, target_column, _cb, warnings: list) -> dict:
    """Train RuleKit regressor and update pipeline state in-place."""
    y = pd.to_numeric(y_raw, errors="coerce")
    valid_mask = ~y.isna()
    if not valid_mask.any():
        raise Exception("Target column is not numeric. For non-numeric labels switch to classification mode.")
    X, y = X.loc[valid_mask], y.loc[valid_mask]
    X_raw = X
    reg_medians = _fit_median_imputer(X)
    X = _apply_median_imputer(X, reg_medians)

    _cb(25, "Training RuleKit (rule induction)...")
    rulekit_model = RuleRegressor()
    rulekit_model.fit(X, y)
    rules = _extract_rules(rulekit_model)
    rulekit_pred = rulekit_model.predict(X)
    mse = round(float(mean_squared_error(y, rulekit_pred)), 6)

    rulekit_importance = _count_rule_features(rules, list(X.columns))

    _cb(55, "K-fold validation...")
    # CV re-imputes per fold, so pass the raw (un-imputed) rows.
    cv = _run_cross_validation_regression(X_raw, y)
    if cv.get("note"):
        warnings.append(cv["note"])

    pipeline.model = rulekit_model
    pipeline.rules = rules
    pipeline.mse = mse
    pipeline.cv_mse = cv["cv_mse"]
    pipeline.cv_std = cv["cv_std"]
    pipeline.cv_mae = cv["cv_mae"]
    pipeline.cv_r2 = cv["cv_r2"]
    pipeline.cv_baseline_mse = cv["cv_baseline_mse"]
    pipeline.cv_repeats = cv.get("n_repeats")
    pipeline.train_accuracy = pipeline.train_balanced_accuracy = pipeline.train_f1_macro = pipeline.train_mcc = None
    pipeline.cv_accuracy = pipeline.cv_balanced_accuracy = pipeline.cv_f1_macro = None
    pipeline.cv_precision_macro = pipeline.cv_recall_macro = pipeline.cv_mcc = None
    pipeline.cv_folds = cv["n_folds"] if cv["cv_mse"] is not None else None
    pipeline.cv_ablation = None
    pipeline.feature_importance = {"rulekit": rulekit_importance}
    pipeline.is_trained = True
    pipeline.target_variable = target_column
    pipeline.predictions = pipeline.prediction_metrics = None
    pipeline._training_columns = list(X.columns)
    pipeline._scaler_mean = [reg_medians.get(col, 0.0) for col in pipeline._training_columns]
    pipeline._scaler_scale = []
    pipeline._label_classes = []
    pipeline.warnings = warnings

    pipeline.save_state()
    _cb(98, "Saving model...")
    return {
        "status": "success",
        "target_mode": "regression",
        "mse": mse,
        "cv_mse": pipeline.cv_mse,
        "cv_std": pipeline.cv_std,
        "cv_mae": pipeline.cv_mae,
        "cv_r2": pipeline.cv_r2,
        "cv_baseline_mse": pipeline.cv_baseline_mse,
        "cv_folds": pipeline.cv_folds,
        "cv_repeats": pipeline.cv_repeats,
        "rules_count": len(rules),
        "rules": rules,
        "feature_spec": pipeline.feature_spec,
        "feature_importance": {"rulekit": rulekit_importance},
        "warnings": warnings,
        "training_data_X": json.loads(pipeline.training_X.to_json(orient="records")),
    }
