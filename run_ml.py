from __future__ import annotations

import pandas as pd
import numpy as np
import os
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score
from ml_toolkit.data_loader import DataLoader, DataSplitsConfig
from ml_toolkit.model_trainer import ModelTrainer
from ml_toolkit.analysis import DataAnalyzer

def fold_classification(dataset_name: str, n_folds=5) -> None:
    """Run multi-class classification pipeline with customizable n-fold cross-validation.
    
    Parameters
    ----------
    n_folds : int, default=5
        Number of folds for cross-validation. Must be >= 2.
    """
    # Load your custom high-dimensional dataset
    
    data = np.load(f"dataset/{dataset_name}.npz")
    X = data["X"]
    y = data["y"]

    # Create DataFrame from your custom data
    feature_names = [f"feature_{i}" for i in range(X.shape[1])]
    df = pd.DataFrame(X, columns=feature_names)
    df["target"] = y

    # Configure n-fold cross-validation
    # Note: When using KFold, each fold automatically uses 1/n_folds as validation set
    cfg = DataSplitsConfig(n_splits=n_folds, shuffle=True, random_state=42, stratify=True)
    loader = DataLoader(data=df, target_col="target", config=cfg)

    # Model configurations for high-dimensional multi-class classification
    models_config = {
        "dnn": {
            "hidden_layers": [256, 128, 32],
            "epochs": 50,
            "batch_size": 64,
            "learning_rate": 0.0001,
            "dropout_rate": 0.2,
            "patience": 10,
        },
        "logreg": {"max_iter": 1000, "penalty": "l2", "C": 0.1},
        "svm": {"C": 1.0, "kernel": "rbf", "probability": True},
        "nb": {},
        "dt": {"max_depth": None, "random_state": 42},
        "rf": {
            "n_estimators": 200,
            "max_depth": 10,
            "max_features": "sqrt",
            "min_samples_split": 10,
            "random_state": 42,
        },
        "xgboost": {
            "n_estimators": 300,
            "max_depth": 4,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.3,
            "random_state": 42,
        },
        "catboost": {
            "iterations": 300,
            "depth": 5,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bylevel": 0.3,
            "random_state": 42,
            "verbose": False,
            "allow_writing_files": False,  # Prevent creating catboost_info folder
        },
        "lgbm": {
            "n_estimators": 300,
            "max_depth": -1,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "random_state": 42,
            "verbose": -1,
        },
    }
    # Create model weights directory
    os.makedirs("model_weights", exist_ok=True)
    # Storage for cross-validation results
    all_results = {model_name: {"y_true": [], "y_pred": [], "metrics": []} for model_name in models_config}
    
    # Perform n-fold cross-validation in main function
    print(f"Task: Multi-Class Classification")
    print(f"Performing {n_folds}-fold cross-validation...\n")
    for fold_idx, (X_train, X_val, y_train, y_val) in enumerate(loader.splits(), 1):
        print(f"Fold {fold_idx}/{n_folds}")
        
        for model_name, model_params in models_config.items():
            # Special handling for DNN: add save_path and validation data
            if model_name == "dnn":
                model_params_copy = model_params.copy()
                model_params_copy["save_path"] = f"model_weights/dnn_fold{fold_idx}_{dataset_name}.pth"
                trainer = ModelTrainer(model_name=model_name, model_params=model_params_copy)
                # Set validation data for DNN early stopping
                trainer.set_validation_data(X_val, y_val)
            else:
                trainer = ModelTrainer(model_name=model_name, model_params=model_params)
            
            # Train model
            print(f"  Training {model_name}...")
            trainer.train(X_train, y_train)

            # Test: get predictions (labels and probabilities)
            result = trainer.predict(X_val)
            y_pred = result.y_pred
            y_proba = result.y_proba
            
            # Calculate metrics for classification
            acc = accuracy_score(y_val, y_pred)
            prec, rec, f1, _ = precision_recall_fscore_support(
                y_val, y_pred, average="macro", zero_division=0
            )
            # For multi-class AUC, use probabilities (one-vs-rest)
            try:
                if y_proba is not None:
                    auc = roc_auc_score(y_val, y_proba, multi_class="ovr", average="macro")
                else:
                    # Fallback if no probabilities available (e.g., some SVM configurations)
                    auc = float("nan")
            except Exception:
                auc = float("nan")
            
            # Store results
            all_results[model_name]["y_true"].append(y_val)
            all_results[model_name]["y_pred"].append(y_pred)
            all_results[model_name]["metrics"].append({
                "accuracy": float(acc),
                "precision": float(prec),
                "recall": float(rec),
                "f1": float(f1),
                "auc": float(auc),
            })
            
            print(
                f"  {model_name}: acc={acc:.4f}, prec={prec:.4f}, "
                f"rec={rec:.4f}, f1={f1:.4f}, auc={auc:.4f}"
            )
        print()
    
    # Aggregate results across folds
    print("\n" + "="*50)
    print("Average Metrics Across All Folds:")
    print("="*50)
    
    metrics_summary = {}
    for model_name, results in all_results.items():
        # Calculate average metrics
        avg_metrics = {}
        for metric_name in ["accuracy", "precision", "recall", "f1"]:
            values = [m[metric_name] for m in results["metrics"]]
            avg_metrics[metric_name] = float(np.mean(values))
        
        metrics_summary[model_name] = avg_metrics
        print(f"\n{model_name}:")
        for metric_name, value in avg_metrics.items():
            print(f"  {metric_name}: {value:.4f}")
    # Save classification results
    os.makedirs("results", exist_ok=True)
    np.savez(f"results/{dataset_name}_classification.npz", **all_results)
    
if __name__ == "__main__":
    # You can customize the number of folds here
    dataset_name = "TCGA_rt4_data"
    fold_classification(dataset_name=dataset_name, n_folds=5)
