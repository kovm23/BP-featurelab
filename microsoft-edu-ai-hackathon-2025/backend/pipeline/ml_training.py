"""Phase 3: Model training, and Phase 5: batch prediction.

This module is the dispatcher that merges feature/label tables and routes into
the regression branch (`pipeline.ml_regression`) or classification branch
(`pipeline.ml_classification`) depending on `pipeline.target_mode`.

Training pipeline:
  1. Preprocess features (one-hot encoding, null handling)
  2. Regression: RuleKit RuleRegressor (see `ml_regression.py`)
  3. Classification: RuleKit classifier with interpretable rules (see `ml_classification.py`)
  4. Cross-validation for classification (K-fold stratified)
  5. Feature importance from rule frequency (RuleKit)
"""
import json
import logging
import os

import numpy as np
import pandas as pd
from rulekit.classification import RuleClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
)

from pipeline.ml_classification import (
    _combined_predict_proba,
    _compute_classification_metrics,
    _ensemble_predict_proba,
    _load_actual_values,
    _model_predict_proba,
    _proba_to_labels,
    _resolve_positive_label,
    _rf_feature_importance,
    _rulekit_classification_predict,
    _run_cross_validation_classification,
    _run_cross_validation_ensemble,
    _train_ensemble_classifier,
    _validate_classification_target,
)
from pipeline.ml_preprocessing import (
    _apply_median_imputer,
    _fit_median_imputer,
    _oversample_minority,
    _preprocess_features,
)
from pipeline.ml_regression import _train_regression_branch
from pipeline.ml_rules import (
    _count_rule_features,
    _extract_rules,
    _filter_rules_by_label,
    _find_covering_rule,
    _find_covering_rules,
    _no_single_rule_match_label,
)
from utils.csv_utils import normalize_media_name

logger = logging.getLogger(__name__)

CLASSIFICATION_POSITIVE_THRESHOLD = float(os.getenv("CLASSIFICATION_POSITIVE_THRESHOLD", "0.45"))


def _prediction_detail(label_classes, proba, row_num: int, fallback_label=None) -> dict:
    """Return a compact label/confidence pair for one model's probability row."""
    label = str(fallback_label) if fallback_label is not None else None
    confidence = None
    if proba is not None and label_classes and row_num < len(proba):
        row = np.asarray(proba[row_num], dtype=float)
        if row.size:
            top_idx = int(np.argmax(row))
            if top_idx < len(label_classes):
                label = str(label_classes[top_idx])
                confidence = round(float(row[top_idx]), 4)
    return {"label": label, "confidence": confidence}


def _labels_from_proba(proba, label_classes):
    if proba is None or not label_classes:
        return None
    return _proba_to_labels(proba, label_classes)


# ---------------------------------------------------------------------------
# Training — private branch helpers
# ---------------------------------------------------------------------------

def _make_progress_cb(progress_cb):
    """Wrap an optional progress callback so it can be called safely."""
    def _cb(pct: int, msg: str) -> None:
        if progress_cb:
            try:
                progress_cb(pct, msg)
            except Exception as e:
                logger.debug("progress_cb failed: %s", e)
    return _cb


def _train_classification_branch(pipeline, X, y_raw, target_column, _cb, warnings: list) -> dict:
    """Train RuleKit + RF/GBT ensemble classifier and update pipeline state in-place.

    RuleKit is trained for human-readable rule extraction.
    RF+GBT ensemble is trained for prediction accuracy.
    Ensemble predictions are used for all metrics; RuleKit rules are shown for interpretability.
    """
    y = _validate_classification_target(y_raw)
    X = X.loc[y.index]
    y_counts = y.value_counts()
    train_majority_class = str(y_counts.idxmax())
    train_baseline_accuracy = round(float(y_counts.max() / max(len(y), 1)), 6)
    medians = _fit_median_imputer(X)
    X = _apply_median_imputer(X, medians)
    label_classes = [str(c) for c in pd.Index(pd.unique(y)).tolist()]
    positive_label = _resolve_positive_label(label_classes, y_reference=y)
    X_fit, y_fit = _oversample_minority(X, y)

    _cb(20, "Training RuleKit classifier (for rules)...")
    rulekit_model = RuleClassifier()
    rulekit_model.fit(X_fit, y_fit)
    rules = _extract_rules(rulekit_model)
    rulekit_importance = _count_rule_features(rules, list(X.columns))

    _cb(45, "Training RF+GBT ensemble (for predictions)...")
    ensemble_model = None
    rf_importance: dict = {}
    try:
        rf_model, gbt_model = _train_ensemble_classifier(X_fit, y_fit)
        ensemble_model = {"rf": rf_model, "gbt": gbt_model}
        rf_importance = _rf_feature_importance(rf_model, list(X.columns), pipeline.feature_spec)
    except Exception as exc:
        logger.warning("Ensemble training failed (%s); falling back to RuleKit for predictions.", exc)

    _cb(65, "Computing predictions...")
    if ensemble_model is not None:
        rf_m, gbt_m = ensemble_model["rf"], ensemble_model["gbt"]
        try:
            y_pred_proba = _combined_predict_proba(rulekit_model, rf_m, gbt_m, X, label_classes)
        except Exception as exc:
            logger.warning("3-way blend failed (%s); using ensemble only.", exc)
            y_pred_proba = _ensemble_predict_proba(rf_m, gbt_m, X, label_classes)
        y_pred = _proba_to_labels(y_pred_proba, label_classes)
    else:
        y_pred, _ = _rulekit_classification_predict(
            rulekit_model, X,
            positive_label=positive_label,
            positive_threshold=CLASSIFICATION_POSITIVE_THRESHOLD,
            label_classes=label_classes,
        )

    _cb(78, "K-fold validation...")
    if ensemble_model is not None:
        cv_results = _run_cross_validation_ensemble(X, y, label_classes)
        if cv_results.get("note"):
            warnings.append(cv_results["note"])
        warnings.append(
            "Predictions use RuleKit (1/3) + RF (1/3) + GBT (1/3) soft vote; "
            "rules shown are from RuleKit."
        )
    else:
        cv_results = _run_cross_validation_classification(
            X, y, positive_threshold=CLASSIFICATION_POSITIVE_THRESHOLD
        )
        if cv_results.get("note"):
            warnings.append(cv_results["note"])

    if positive_label and ensemble_model is None:
        warnings.append(
            f"Classification threshold policy active: "
            f"positive_label='{positive_label}', threshold={CLASSIFICATION_POSITIVE_THRESHOLD:.2f}"
        )

    pipeline.model = rulekit_model
    pipeline.xgb_model = ensemble_model
    pipeline.rules = rules
    pipeline.mse = None
    pipeline.cv_mse = pipeline.cv_std = pipeline.cv_mae = None
    pipeline.train_accuracy = round(float(accuracy_score(y, y_pred)), 6)
    pipeline.train_balanced_accuracy = round(float(balanced_accuracy_score(y, y_pred)), 6)
    pipeline.train_f1_macro = round(float(f1_score(y, y_pred, average="macro", zero_division=0)), 6)
    pipeline.train_mcc = round(float(matthews_corrcoef(y, y_pred)), 6)
    pipeline.train_baseline_accuracy = train_baseline_accuracy
    pipeline.train_majority_class = train_majority_class
    pipeline.cv_accuracy = cv_results.get("cv_accuracy")
    pipeline.cv_balanced_accuracy = cv_results.get("cv_balanced_accuracy")
    pipeline.cv_f1_macro = cv_results.get("cv_f1_macro")
    pipeline.cv_precision_macro = cv_results.get("cv_precision_macro")
    pipeline.cv_recall_macro = cv_results.get("cv_recall_macro")
    pipeline.cv_mcc = cv_results.get("cv_mcc")
    pipeline.cv_folds = cv_results.get("n_folds")
    pipeline.cv_repeats = cv_results.get("n_repeats")
    pipeline.cv_metric_std = {
        k: cv_results[k] for k in cv_results if k.startswith("cv_") and k.endswith("_std")
    }
    pipeline.cv_ablation = cv_results.get("cv_ablation")
    pipeline.cv_r2 = pipeline.cv_baseline_mse = None
    pipeline.warnings = warnings
    pipeline.feature_importance = {"rulekit": rulekit_importance, "rf": rf_importance}
    pipeline.is_trained = True
    pipeline.target_variable = target_column
    pipeline.predictions = pipeline.prediction_metrics = None
    pipeline._training_columns = list(X.columns)
    pipeline._scaler_mean = [medians.get(col, 0.0) for col in pipeline._training_columns]
    pipeline._scaler_scale = []
    pipeline._label_classes = label_classes
    pipeline._positive_label = positive_label

    pipeline.save_state()
    _cb(98, "Saving model...")
    return {
        "status": "success",
        "target_mode": "classification",
        "train_accuracy": pipeline.train_accuracy,
        "train_balanced_accuracy": pipeline.train_balanced_accuracy,
        "train_f1_macro": pipeline.train_f1_macro,
        "train_mcc": pipeline.train_mcc,
        "train_baseline_accuracy": pipeline.train_baseline_accuracy,
        "train_majority_class": pipeline.train_majority_class,
        **{k: cv_results.get(k) for k in ("cv_accuracy", "cv_balanced_accuracy", "cv_f1_macro",
                                            "cv_precision_macro", "cv_recall_macro", "cv_mcc")},
        "cv_folds": cv_results.get("n_folds"),
        "cv_repeats": pipeline.cv_repeats,
        "cv_metric_std": pipeline.cv_metric_std,
        "cv_ablation": pipeline.cv_ablation,
        "rules_count": len(rules),
        "rules": rules,
        "feature_spec": pipeline.feature_spec,
        "feature_importance": {"rulekit": rulekit_importance, "rf": rf_importance},
        "warnings": warnings,
        "training_data_X": json.loads(pipeline.training_X.to_json(orient="records")),
    }


# ---------------------------------------------------------------------------
# Training — public entry point
# ---------------------------------------------------------------------------

def train_model(pipeline, target_column: str, progress_cb=None) -> dict:
    """Train a model from stored training_X + training_Y_df.

    *progress_cb(pct: int, msg: str)* is called at key stages (optional).
    Updates pipeline state in-place and persists to disk.
    Returns a result dict suitable for JSON serialisation.
    """
    if pipeline.training_X is None:
        raise Exception("Phase 2 (feature extraction) must be completed first.")
    if pipeline.training_Y_df is None:
        raise Exception("Missing dataset_Y (CSV with labels). It must be included in the training ZIP.")

    df_gt = pipeline.training_Y_df.copy()
    df_gt = df_gt.rename(columns={df_gt.columns[0]: "media_name"})

    df_x = pipeline.training_X.copy()
    df_x["media_name"] = df_x["media_name"].astype(str).str.strip()
    df_gt["media_name"] = df_gt["media_name"].astype(str).str.strip()
    df_x["_media_join_key"] = df_x["media_name"].apply(normalize_media_name)
    df_gt["_media_join_key"] = df_gt["media_name"].apply(normalize_media_name)

    df_merged = pd.merge(df_x, df_gt, on="_media_join_key", how="inner", suffixes=("_x", "_y"))
    if "media_name_x" in df_merged.columns:
        df_merged["media_name"] = df_merged["media_name_x"]
    if df_merged.empty:
        raise Exception(
            "No data remained after joining dataset_X with dataset_Y. "
            "Check that the file names in the CSV match the media names (without extension)."
        )

    feature_cols = [c for c in pipeline.feature_spec if c in df_merged.columns]
    vid_cols = [c for c in df_merged.columns if c.startswith("vid_") and c not in set(feature_cols)]
    feature_cols = feature_cols + vid_cols
    if not feature_cols:
        raise Exception("None of the features were found in the data.")
    X = _preprocess_features(df_merged[feature_cols])

    if target_column in df_merged.columns:
        y_raw = df_merged[target_column]
    else:
        found = [c for c in df_merged.columns if c.lower() == target_column.lower()]
        if found:
            y_raw = df_merged[found[0]]
        else:
            raise Exception(
                f"Column '{target_column}' not found in CSV. "
                f"Available columns: {list(df_gt.columns)}"
            )

    _cb = _make_progress_cb(progress_cb)
    target_mode = getattr(pipeline, "target_mode", "regression")
    _cb(15, "Features ready (no scaling)...")
    warnings: list = []

    if target_mode == "classification":
        return _train_classification_branch(pipeline, X, y_raw, target_column, _cb, warnings)
    return _train_regression_branch(pipeline, X, y_raw, target_column, _cb, warnings)


# ---------------------------------------------------------------------------
# Batch prediction
# ---------------------------------------------------------------------------

def predict_batch(pipeline, testing_Y_df: pd.DataFrame | None = None, progress_cb=None) -> dict:
    """Predict for all objects in testing_X using the trained model.

    Optionally compares with testing_Y_df for evaluation metrics.
    """
    _cb = _make_progress_cb(progress_cb)

    if not pipeline.is_trained:
        raise Exception("Model is not trained. Complete Phase 3 first.")
    if pipeline.testing_X is None or pipeline.testing_X.empty:
        raise Exception("Missing testing dataset_X. Complete Phase 4 first.")

    _cb(10, "Preprocessing testing features...")
    feature_cols = [c for c in pipeline.feature_spec if c in pipeline.testing_X.columns]
    vid_cols = [c for c in pipeline.testing_X.columns if c.startswith("vid_") and c not in set(feature_cols)]
    feature_cols = feature_cols + vid_cols
    X_test = _preprocess_features(
        pipeline.testing_X[feature_cols],
        training_columns=pipeline._training_columns,
    )

    target_mode = getattr(pipeline, "target_mode", "regression")

    # ------------------------------------------------------------------ classification
    if target_mode == "classification":
        rulekit_classifier = getattr(pipeline, "model", None)
        if rulekit_classifier is None:
            raise Exception("Classification model is missing. Train Phase 3 again.")

        medians = dict(zip(pipeline._training_columns, pipeline._scaler_mean))
        X_test = _apply_median_imputer(X_test, medians)
        label_classes = getattr(pipeline, "_label_classes", None) or None
        positive_label = (
            getattr(pipeline, "_positive_label", None)
            or _resolve_positive_label(label_classes or [])
        )

        rulekit_pred_labels, rulekit_pred_proba = _rulekit_classification_predict(
            rulekit_classifier, X_test,
            positive_label=positive_label,
            positive_threshold=CLASSIFICATION_POSITIVE_THRESHOLD,
            label_classes=label_classes,
        )
        y_pred, y_pred_proba = rulekit_pred_labels, rulekit_pred_proba
        rf_pred_proba = gbt_pred_proba = None
        rf_pred_labels = gbt_pred_labels = None

        ensemble = getattr(pipeline, "xgb_model", None)
        if ensemble is not None and isinstance(ensemble, dict):
            _cb(25, "RuleKit + RF + GBT combined predictions...")
            rf_m = ensemble.get("rf")
            gbt_m = ensemble.get("gbt")
            if rf_m is not None and gbt_m is not None and label_classes:
                try:
                    if rulekit_pred_proba is None:
                        raise RuntimeError("RuleKit probabilities unavailable")
                    rf_pred_proba = _model_predict_proba(rf_m, X_test, label_classes)
                    gbt_pred_proba = _model_predict_proba(gbt_m, X_test, label_classes)
                    y_pred_proba = (rulekit_pred_proba + rf_pred_proba + gbt_pred_proba) / 3.0
                except Exception as exc:
                    logger.warning("3-way blend failed at prediction (%s); using ensemble only.", exc)
                    rf_pred_proba = _model_predict_proba(rf_m, X_test, label_classes)
                    gbt_pred_proba = _model_predict_proba(gbt_m, X_test, label_classes)
                    y_pred_proba = _ensemble_predict_proba(rf_m, gbt_m, X_test, label_classes)
                y_pred = _proba_to_labels(y_pred_proba, label_classes)
                rf_pred_labels = _labels_from_proba(rf_pred_proba, label_classes)
                gbt_pred_labels = _labels_from_proba(gbt_pred_proba, label_classes)
            else:
                _cb(25, "RuleKit classification predictions (ensemble unavailable)...")
        else:
            _cb(25, "RuleKit classification predictions...")

        coverage_matrix = None
        if rulekit_classifier is not None and hasattr(rulekit_classifier, "get_coverage_matrix") and pipeline.rules:
            try:
                coverage_matrix = rulekit_classifier.get_coverage_matrix(X_test)
            except Exception as e:
                logger.warning("get_coverage_matrix failed: %s", e)

        actual_values = _load_actual_values(testing_Y_df, pipeline.target_variable, numeric=False)

        results, pred_list, actual_list = [], [], []
        total_items = len(pipeline.testing_X)
        _cb(60, f"Building results (0/{total_items})...")
        report_every = max(1, total_items // 10)

        for row_num, (i, row) in enumerate(pipeline.testing_X.iterrows()):
            if row_num % report_every == 0:
                _cb(60 + int(((row_num + 1) / total_items) * 28),
                    f"Building results ({row_num + 1}/{total_items})...")

            media_name = str(row.get("media_name", f"object_{i}"))
            pred_label = str(y_pred[row_num])
            confidence = float(np.max(y_pred_proba[row_num])) if y_pred_proba is not None else None
            rulekit_label = str(rulekit_pred_labels[row_num]) if row_num < len(rulekit_pred_labels) else None
            rf_label = str(rf_pred_labels[row_num]) if rf_pred_labels is not None and row_num < len(rf_pred_labels) else None
            gbt_label = str(gbt_pred_labels[row_num]) if gbt_pred_labels is not None and row_num < len(gbt_pred_labels) else None

            rule_applied = _no_single_rule_match_label(rulekit_label)
            top_rules = []
            if coverage_matrix is not None and row_num < len(coverage_matrix):
                covered = np.where(np.asarray(coverage_matrix[row_num]).astype(int) > 0)[0]
                covered_rules = [
                    pipeline.rules[int(rule_idx)]
                    for rule_idx in covered
                    if int(rule_idx) < len(pipeline.rules)
                ]
                top_rules = _filter_rules_by_label(covered_rules, rulekit_label)[:3]
            elif pipeline.rules:
                top_rules = _find_covering_rules(
                    row,
                    pipeline.rules,
                    max_rules=3,
                    expected_label=rulekit_label,
                )
            if top_rules:
                rule_applied = top_rules[0]

            item = {
                "media_name": media_name,
                "predicted_label": pred_label,
                "confidence": round(confidence, 4) if confidence is not None else None,
                "ensemble_override": bool(rulekit_label is not None and pred_label != rulekit_label),
                "rulekit_prediction": rulekit_label,
                "rf_prediction": rf_label,
                "gbt_prediction": gbt_label,
                "confidence_breakdown": {
                    "final": _prediction_detail(label_classes, y_pred_proba, row_num, pred_label),
                    "rulekit": _prediction_detail(label_classes, rulekit_pred_proba, row_num, rulekit_label),
                    "rf": _prediction_detail(label_classes, rf_pred_proba, row_num, rf_label),
                    "gbt": _prediction_detail(label_classes, gbt_pred_proba, row_num, gbt_label),
                },
                "rule_applied": rule_applied,
                "top_rules": top_rules,
                "extracted_features": {k: row[k] for k in pipeline.feature_spec if k in row},
            }
            media_key = normalize_media_name(media_name)
            if media_key in actual_values:
                item["actual_label"] = actual_values[media_key]
                pred_list.append(pred_label)
                actual_list.append(actual_values[media_key])
            results.append(item)

        _cb(92, "Computing evaluation metrics...")
        metrics = _compute_classification_metrics(actual_list, pred_list, results)
        pipeline.predictions = results
        pipeline.prediction_metrics = metrics
        pipeline.save_state()
        return {"predictions": results, "metrics": metrics}

    # ------------------------------------------------------------------ regression
    _cb(25, "RuleKit predictions...")
    reg_medians = dict(zip(pipeline._training_columns, pipeline._scaler_mean))
    X_test = _apply_median_imputer(X_test, reg_medians)
    rulekit_pred = pipeline.model.predict(X_test)

    predictions = rulekit_pred

    actual_values = _load_actual_values(testing_Y_df, pipeline.target_variable, numeric=True)

    results, pred_list, actual_list = [], [], []
    total_items = len(pipeline.testing_X)
    _cb(60, f"Building results (0/{total_items})...")
    report_every = max(1, total_items // 10)

    for row_num, (i, row) in enumerate(pipeline.testing_X.iterrows()):
        if row_num % report_every == 0:
            _cb(60 + int(((row_num + 1) / total_items) * 28),
                f"Building results ({row_num + 1}/{total_items})...")

        pred_score = float(predictions[row_num])
        media_name = str(row.get("media_name", f"object_{i}"))
        media_key = normalize_media_name(media_name)
        rule = _find_covering_rule(row, pipeline.rules) if pipeline.rules else "Default rule"

        item = {
            "media_name": media_name,
            "predicted_score": round(pred_score, 4),
            "rule_applied": rule,
            "extracted_features": {k: row[k] for k in pipeline.feature_spec if k in row},
        }
        if media_key in actual_values:
            item["actual_score"] = round(actual_values[media_key], 4)
            pred_list.append(pred_score)
            actual_list.append(actual_values[media_key])
        results.append(item)

    _cb(92, "Computing evaluation metrics...")
    metrics = None
    if pred_list and actual_list:
        pred_arr, actual_arr = np.array(pred_list), np.array(actual_list)
        mse = float(np.mean((pred_arr - actual_arr) ** 2))
        mae = float(np.mean(np.abs(pred_arr - actual_arr)))
        correlation = (
            float(np.corrcoef(pred_arr, actual_arr)[0, 1])
            if len(pred_arr) > 1 and np.std(pred_arr) > 0 and np.std(actual_arr) > 0
            else None
        )
        metrics = {
            "mode": "regression",
            "mse": round(mse, 6),
            "mae": round(mae, 6),
            "correlation": round(correlation, 4) if correlation is not None else None,
            "matched_count": len(pred_list),
            "total_count": len(results),
        }

    pipeline.predictions = results
    pipeline.prediction_metrics = metrics
    pipeline.save_state()
    return {"predictions": results, "metrics": metrics}
