"""
XGBoost model for freight delivery prediction.

Supports both binary classification (on-time vs late) and ETA regression
(predict delay in minutes). Includes Optuna-based hyperparameter tuning.
"""

import numpy as np
import pandas as pd
import xgboost as xgb
import optuna
from sklearn.metrics import roc_auc_score, f1_score, mean_absolute_error
import joblib
from pathlib import Path

from src.features.pipeline import FEATURE_COLUMNS, TARGET_CLASSIFICATION, TARGET_REGRESSION


class FreightXGBoost:
    """XGBoost model for delivery prediction — classification or regression."""

    def __init__(self, task: str = "classification", params: dict | None = None):
        """
        Args:
            task: 'classification' for on-time prediction, 'regression' for ETA/delay prediction
            params: XGBoost hyperparameters. If None, uses sensible defaults.
        """
        assert task in ("classification", "regression")
        self.task = task
        self.name = f"XGBoost_{task}"

        default_params = {
            "max_depth": 6,
            "learning_rate": 0.05,
            "n_estimators": 450,
            "min_child_weight": 5,
            "subsample": 0.8,
            "colsample_bytree": 0.7,
            "random_state": 42,
            "n_jobs": -1,
        }
        if task == "classification":
            default_params["objective"] = "binary:logistic"
            default_params["eval_metric"] = "auc"
        else:
            default_params["objective"] = "reg:squarederror"
            default_params["eval_metric"] = "mae"

        self.params = {**default_params, **(params or {})}
        self.model = None
        self.feature_columns = FEATURE_COLUMNS

    def _get_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract feature columns, filling missing with defaults."""
        available = [c for c in self.feature_columns if c in df.columns]
        X = df[available].copy()
        for col in X.columns:
            if X[col].dtype == "object":
                X[col] = X[col].astype("category").cat.codes
        return X

    def fit(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame | None = None,
        verbose: bool = True,
    ) -> "FreightXGBoost":
        """Train the model."""
        target = TARGET_CLASSIFICATION if self.task == "classification" else TARGET_REGRESSION
        X_train = self._get_features(train_df)
        y_train = train_df[target]

        if self.task == "classification":
            self.model = xgb.XGBClassifier(**self.params)
        else:
            self.model = xgb.XGBRegressor(**self.params)

        fit_kwargs = {}
        if val_df is not None:
            X_val = self._get_features(val_df)
            y_val = val_df[target]
            fit_kwargs["eval_set"] = [(X_val, y_val)]
            if verbose:
                fit_kwargs["verbose"] = 50
            else:
                fit_kwargs["verbose"] = False

        self.model.fit(X_train, y_train, **fit_kwargs)

        if verbose:
            train_pred = self.predict_proba(train_df) if self.task == "classification" else self.predict(train_df)
            if self.task == "classification":
                auc = roc_auc_score(y_train, train_pred)
                print(f"Train AUC: {auc:.4f}")
            else:
                mae = mean_absolute_error(y_train, train_pred)
                print(f"Train MAE: {mae:.2f} minutes")

        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        """Predict on-time probability (classification only)."""
        assert self.task == "classification", "predict_proba only for classification"
        X = self._get_features(df)
        return self.model.predict_proba(X)[:, 1]

    def predict(self, df: pd.DataFrame, threshold: float = 0.5) -> np.ndarray:
        """Predict binary label (classification) or delay minutes (regression)."""
        X = self._get_features(df)
        if self.task == "classification":
            probas = self.model.predict_proba(X)[:, 1]
            return (probas >= threshold).astype(int)
        else:
            return self.model.predict(X)

    def feature_importance(self) -> pd.DataFrame:
        """Return feature importance sorted by gain."""
        importance = self.model.get_booster().get_score(importance_type="gain")
        features = self._get_features(pd.DataFrame(columns=self.feature_columns))
        result = pd.DataFrame(
            {"feature": list(importance.keys()), "importance": list(importance.values())}
        ).sort_values("importance", ascending=False)
        return result

    def save(self, path: str) -> None:
        joblib.dump({"model": self.model, "params": self.params, "task": self.task}, path)
        print(f"Model saved to {path}")

    @classmethod
    def load(cls, path: str) -> "FreightXGBoost":
        data = joblib.load(path)
        instance = cls(task=data["task"], params=data["params"])
        instance.model = data["model"]
        return instance


def tune_hyperparameters(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    task: str = "classification",
    n_trials: int = 50,
) -> dict:
    """Bayesian hyperparameter optimization with Optuna."""
    target = TARGET_CLASSIFICATION if task == "classification" else TARGET_REGRESSION

    feature_cols = [c for c in FEATURE_COLUMNS if c in train_df.columns]
    X_train = train_df[feature_cols].copy()
    y_train = train_df[target]
    X_val = val_df[feature_cols].copy()
    y_val = val_df[target]

    for col in X_train.columns:
        if X_train[col].dtype == "object":
            X_train[col] = X_train[col].astype("category").cat.codes
            X_val[col] = X_val[col].astype("category").cat.codes

    def objective(trial):
        params = {
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "n_estimators": trial.suggest_int("n_estimators", 100, 1000),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "random_state": 42,
            "n_jobs": -1,
        }

        if task == "classification":
            params["objective"] = "binary:logistic"
            model = xgb.XGBClassifier(**params)
            model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
            pred = model.predict_proba(X_val)[:, 1]
            return roc_auc_score(y_val, pred)
        else:
            params["objective"] = "reg:squarederror"
            model = xgb.XGBRegressor(**params)
            model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
            pred = model.predict(X_val)
            return -mean_absolute_error(y_val, pred)  # negative because Optuna maximizes

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    print(f"\nBest trial: {study.best_trial.value:.4f}")
    print(f"Best params: {study.best_trial.params}")
    return study.best_trial.params
