"""Cross-validation plumbing (RuleKit replaced by sklearn trees: no JVM needed)."""
import numpy as np
import pandas as pd
import pytest
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

import pipeline.ml_classification as mc
import pipeline.ml_regression as mr


class _FakeRuleClassifier:
    def fit(self, X, y):
        self.m = DecisionTreeClassifier(max_depth=2, random_state=0).fit(X, y)
        self.label_unique_values = list(self.m.classes_)
        return self

    def predict(self, X):
        return self.m.predict(X)

    def predict_proba(self, X):
        return self.m.predict_proba(X)


class _FakeRuleRegressor:
    def fit(self, X, y):
        self.m = DecisionTreeRegressor(max_depth=3, random_state=0).fit(X, y)
        return self

    def predict(self, X):
        return self.m.predict(X)


@pytest.fixture(autouse=True)
def _no_jvm(monkeypatch):
    monkeypatch.setattr(mc, "RuleClassifier", _FakeRuleClassifier)
    monkeypatch.setattr(mr, "RuleRegressor", _FakeRuleRegressor)


def _data(n=45, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n)})
    X.loc[:2, "a"] = np.nan  # missing values must be imputed per fold
    return X, rng


def test_regression_cv_reports_r2_and_baseline():
    X, rng = _data()
    y = pd.Series(3 * X["b"] + rng.normal(scale=0.3, size=len(X)))
    cv = mr._run_cross_validation_regression(X, y)

    assert cv["cv_mse"] is not None and cv["cv_std"] >= 0
    assert cv["n_repeats"] == mc.CV_REPEATS
    assert cv["cv_mse"] < cv["cv_baseline_mse"]  # beats predicting the mean
    assert 0 < cv["cv_r2"] <= 1


def test_regression_cv_skipped_for_tiny_data():
    X = pd.DataFrame({"a": [1.0, 2.0, 3.0]})
    cv = mr._run_cross_validation_regression(X, pd.Series([1.0, 2.0, 3.0]))
    assert cv["cv_mse"] is None and "note" in cv


def test_ensemble_cv_returns_std_and_ablation():
    X, rng = _data(60)
    y = pd.Series(np.where(X["b"] + rng.normal(scale=0.8, size=len(X)) > 0, "p", "n"))
    cv = mc._run_cross_validation_ensemble(X, y, ["p", "n"])

    assert set(cv["cv_ablation"]) == {"ensemble", "rulekit", "rf", "gbt"}
    assert cv["cv_accuracy"] == cv["cv_ablation"]["ensemble"]["accuracy"]["mean"]
    assert cv["cv_accuracy_std"] >= 0
    for model in cv["cv_ablation"].values():
        for stats in model.values():
            assert 0 <= stats["std"] and -1 <= stats["mean"] <= 1


def test_classification_cv_unavailable_with_singleton_class():
    X = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0]})
    y = pd.Series(["x", "x", "x", "y"])
    cv = mc._run_cross_validation_ensemble(X, y, ["x", "y"])
    assert cv["cv_accuracy"] is None and cv["note"]
