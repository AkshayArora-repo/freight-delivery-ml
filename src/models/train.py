"""
Training orchestrator: runs the full model progression from rules → XGBoost → neural net.
Logs all experiments to MLflow.
"""

import pandas as pd
import mlflow
from pathlib import Path

from src.features.pipeline import (
    build_features, temporal_train_val_test_split,
    FEATURE_COLUMNS, TARGET_CLASSIFICATION, TARGET_REGRESSION,
)
from src.models.rules_baseline import RulesBaseline
from src.models.xgboost_model import FreightXGBoost, tune_hyperparameters
from src.models.neural_model import FreightNeuralModel
from src.evaluation.metrics import evaluate_classification, evaluate_regression, print_report


def run_training_pipeline(
    data_path: str = "data/deliveries.parquet",
    tune: bool = False,
    train_neural: bool = True,
    mlflow_experiment: str = "freight-delivery-ml",
) -> dict:
    """
    Full training pipeline:
    1. Load and featurize data
    2. Temporal split
    3. Train rules baseline, XGBoost classifier, XGBoost regressor, neural net
    4. Evaluate all models
    5. Log to MLflow
    """
    print("=" * 60)
    print("FREIGHT DELIVERY ML — TRAINING PIPELINE")
    print("=" * 60)

    # Load data
    print("\n[1/5] Loading data...")
    df = pd.read_parquet(data_path)
    print(f"Loaded {len(df):,} deliveries")

    # Feature engineering
    print("\n[2/5] Building features...")
    df = build_features(df)

    # Temporal split
    print("\n[3/5] Splitting data (temporal)...")
    train, val, test = temporal_train_val_test_split(df)

    results = {}
    mlflow.set_experiment(mlflow_experiment)

    # --- Model 1: Rules Baseline ---
    print("\n[4/5] Training models...")
    print("\n--- Rules Baseline ---")
    with mlflow.start_run(run_name="rules_baseline"):
        rules = RulesBaseline().fit(train)
        rules_pred = rules.predict_proba(test)
        rules_metrics = evaluate_classification(test[TARGET_CLASSIFICATION].values, rules_pred)
        print_report("Rules Baseline", rules_metrics)
        mlflow.log_metrics({f"rules_{k}": v for k, v in rules_metrics.items()})
        results["rules"] = rules_metrics

    # --- Model 2: XGBoost Classification ---
    print("\n--- XGBoost Classification ---")
    with mlflow.start_run(run_name="xgboost_classification"):
        if tune:
            print("Tuning hyperparameters...")
            best_params = tune_hyperparameters(train, val, task="classification", n_trials=30)
            xgb_clf = FreightXGBoost(task="classification", params=best_params)
        else:
            xgb_clf = FreightXGBoost(task="classification")

        xgb_clf.fit(train, val)
        xgb_pred = xgb_clf.predict_proba(test)
        xgb_metrics = evaluate_classification(test[TARGET_CLASSIFICATION].values, xgb_pred)
        print_report("XGBoost Classification", xgb_metrics)

        # Feature importance
        fi = xgb_clf.feature_importance()
        print("\nTop 10 features:")
        print(fi.head(10).to_string(index=False))

        mlflow.log_metrics({f"xgb_clf_{k}": v for k, v in xgb_metrics.items()})
        mlflow.log_params(xgb_clf.params)

        # Save model
        xgb_clf.save("data/xgb_classifier.joblib")
        results["xgb_classification"] = xgb_metrics

    # --- Model 3: XGBoost Regression (ETA) ---
    print("\n--- XGBoost Regression (Delay Prediction) ---")
    with mlflow.start_run(run_name="xgboost_regression"):
        if tune:
            best_params_reg = tune_hyperparameters(train, val, task="regression", n_trials=30)
            xgb_reg = FreightXGBoost(task="regression", params=best_params_reg)
        else:
            xgb_reg = FreightXGBoost(task="regression")

        xgb_reg.fit(train, val)
        reg_pred = xgb_reg.predict(test)
        reg_metrics = evaluate_regression(test[TARGET_REGRESSION].values, reg_pred)
        print_report("XGBoost Regression", reg_metrics)

        mlflow.log_metrics({f"xgb_reg_{k}": v for k, v in reg_metrics.items()})

        xgb_reg.save("data/xgb_regressor.joblib")
        results["xgb_regression"] = reg_metrics

    # --- Model 4: Neural Network (optional) ---
    if train_neural:
        print("\n--- Neural Network with Entity Embeddings ---")
        with mlflow.start_run(run_name="neural_net_classification"):
            nn_model = FreightNeuralModel(
                task="classification",
                epochs=15,
                batch_size=2048,
                lr=0.001,
            )
            nn_model.fit(train, val)
            nn_pred = nn_model.predict_proba(test)
            nn_metrics = evaluate_classification(test[TARGET_CLASSIFICATION].values, nn_pred)
            print_report("Neural Net Classification", nn_metrics)

            mlflow.log_metrics({f"nn_clf_{k}": v for k, v in nn_metrics.items()})
            results["neural_classification"] = nn_metrics

            # Extract carrier embeddings for analysis
            carrier_embs = nn_model.get_embeddings("carrier_id")
            carrier_embs.to_csv("data/carrier_embeddings.csv")
            print(f"\nCarrier embeddings saved ({carrier_embs.shape})")

    # --- Summary ---
    print("\n" + "=" * 60)
    print("MODEL COMPARISON SUMMARY")
    print("=" * 60)
    summary = pd.DataFrame(results).T
    print(summary.to_string())

    summary.to_csv("data/model_comparison.csv")
    print("\nResults saved to data/model_comparison.csv")

    return results


if __name__ == "__main__":
    run_training_pipeline(tune=False, train_neural=True)
