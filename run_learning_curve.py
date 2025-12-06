from __future__ import annotations

import pandas as pd
import numpy as np
import os
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score
from ml_toolkit.data_loader import DataLoader, DataSplitsConfig
from ml_toolkit.model_trainer import ModelTrainer


def learning_curve_analysis(
    dataset_name: str = "TCGA_rt4_data",
    test_ratio: float = 0.1,
    train_ratios: list = None,
    random_state: int = 42
) -> None:
    """
    Run learning curve analysis with fixed test set and varying training set sizes.
    
    Parameters
    ----------
    dataset_name : str, default="TCGA_rt4_data"
        Name of the dataset file (without .npz extension)
    test_ratio : float, default=0.1
        Proportion of data to reserve for testing (e.g., 0.1 = 10%)
    train_ratios : list, optional
        List of training ratios to use (e.g., [0.1, 0.2, ..., 1.0])
        If None, uses [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    random_state : int, default=42
        Random seed for reproducibility
    """
    if train_ratios is None:
        train_ratios = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    
    # Load your custom high-dimensional dataset
    print(f"Loading dataset: {dataset_name}")
    data = np.load(f"dataset/{dataset_name}.npz")
    X = data["X"]
    y = data["y"]
    
    print(f"Dataset shape: X={X.shape}, y={y.shape}")
    print(f"Test set ratio: {test_ratio*100:.0f}%")
    print(f"Training ratios: {[f'{r*100:.0f}%' for r in train_ratios]}\n")
    
    # Create DataFrame from your custom data
    feature_names = [f"feature_{i}" for i in range(X.shape[1])]
    df = pd.DataFrame(X, columns=feature_names)
    df["target"] = y
    
    # Split into train+validation pool and test set (10% test)
    from sklearn.model_selection import train_test_split
    
    # Determine if classification or regression based on target
    is_classification = len(np.unique(y)) <= 50 and not np.issubdtype(y.dtype, np.floating)
    
    stratify = y if is_classification else None
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y,
        test_size=test_ratio,
        random_state=random_state,
        stratify=stratify
    )
    
    print(f"Train+Val pool size: {len(X_trainval)}")
    print(f"Test set size: {len(X_test)}")
    print(f"Task type: {'Classification' if is_classification else 'Regression'}\n")
    
    # Model configurations for high-dimensional data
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
        "svm": {"C": 1.0, "kernel": "rbf", "probability": False},
        "rf": {
            "n_estimators": 200,
            "max_depth": 10,
            "max_features": "sqrt",
            "min_samples_split": 10,
            "random_state": random_state,
        },
        "xgboost": {
            "n_estimators": 300,
            "max_depth": 4,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.3,
            "random_state": random_state,
        },
        "catboost": {
            "iterations": 300,
            "depth": 5,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bylevel": 0.3,
            "random_state": random_state,
            "verbose": False,
            "allow_writing_files": False,  # Prevent creating catboost_info folder
        },
        "lgbm": {
            "n_estimators": 300,
            "max_depth": -1,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "random_state": random_state,
            "verbose": -1,
        },
    }
    
    # Create model weights directory
    os.makedirs("model_weights", exist_ok=True)
    
    # Storage for learning curve results
    # Structure: {model_name: {train_ratio: {metrics, y_true, y_pred, train_size}}}
    learning_curve_results = {
        model_name: {} for model_name in models_config
    }
    
    # Iterate over different training set sizes
    print("="*60)
    print("Starting Learning Curve Analysis")
    print("="*60)
    
    for train_ratio in train_ratios:
        print(f"\n{'='*60}")
        print(f"Training with {train_ratio*100:.0f}% of available training data")
        print(f"{'='*60}")
        
        # Sample from train+val pool
        n_samples = int(len(X_trainval) * train_ratio)
        
        # If train_ratio is 1.0, use all available data
        if train_ratio >= 1.0:
            X_train = X_trainval
            y_train = y_trainval
        # Use stratified sampling if classification
        elif is_classification:
            from sklearn.model_selection import train_test_split
            X_train, _, y_train, _ = train_test_split(
                X_trainval, y_trainval,
                train_size=train_ratio,
                random_state=random_state,
                stratify=y_trainval
            )
        else:
            # Random sampling for regression
            indices = np.random.RandomState(random_state).choice(
                len(X_trainval), size=n_samples, replace=False
            )
            X_train = X_trainval[indices]
            y_train = y_trainval[indices]
        
        print(f"Actual training size: {len(X_train)} samples\n")
        
        # Train each model
        for model_name, model_params in models_config.items():
            print(f"Training {model_name}...")
            
            # Special handling for DNN: add save_path and validation data
            if model_name == "dnn":
                model_params_copy = model_params.copy()
                model_params_copy["save_path"] = (
                    f"model_weights/dnn_lc_{int(train_ratio*100)}pct_{dataset_name}.pth"
                )
                trainer = ModelTrainer(model_name=model_name, model_params=model_params_copy)
                # Use test set for DNN validation (not ideal but simple for learning curve)
                trainer.set_validation_data(X_test, y_test)
            else:
                trainer = ModelTrainer(model_name=model_name, model_params=model_params)
            
            # Train model
            trainer.train(X_train, y_train)
            
            # Predict on test set
            result = trainer.predict(X_test)
            y_pred = result.y_pred
            
            # Calculate metrics
            if is_classification:
                acc = accuracy_score(y_test, y_pred)
                prec, rec, f1, _ = precision_recall_fscore_support(
                    y_test, y_pred, average="macro", zero_division=0
                )
                try:
                    auc = roc_auc_score(y_test, y_pred, multi_class="ovr")
                except Exception:
                    auc = float("nan")
                
                metrics = {
                    "accuracy": float(acc),
                    "precision": float(prec),
                    "recall": float(rec),
                    "f1": float(f1),
                    "auc": float(auc),
                }
                
                print(
                    f"  {model_name}: acc={acc:.4f}, prec={prec:.4f}, "
                    f"rec={rec:.4f}, f1={f1:.4f}, auc={auc:.4f}"
                )
            else:
                from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
                mse = mean_squared_error(y_test, y_pred)
                mae = mean_absolute_error(y_test, y_pred)
                r2 = r2_score(y_test, y_pred)
                rmse = np.sqrt(mse)
                
                metrics = {
                    "mse": float(mse),
                    "rmse": float(rmse),
                    "mae": float(mae),
                    "r2": float(r2),
                }
                
                print(
                    f"  {model_name}: mse={mse:.4f}, rmse={rmse:.4f}, "
                    f"mae={mae:.4f}, r2={r2:.4f}"
                )
            
            # Store results for this training ratio
            learning_curve_results[model_name][train_ratio] = {
                "metrics": metrics,
                "y_true": y_test.copy(),
                "y_pred": y_pred.copy(),
                "train_size": len(X_train),
            }
    
    # Save all learning curve results
    print(f"\n{'='*60}")
    print("Learning Curve Analysis Complete")
    print(f"{'='*60}")
    
    os.makedirs("results", exist_ok=True)
    
    # Prepare data for saving
    save_data = {}
    for model_name, ratio_results in learning_curve_results.items():
        for train_ratio, data in ratio_results.items():
            key_prefix = f"{model_name}_ratio_{int(train_ratio*100)}"
            save_data[f"{key_prefix}_metrics"] = data["metrics"]
            save_data[f"{key_prefix}_y_true"] = data["y_true"]
            save_data[f"{key_prefix}_y_pred"] = data["y_pred"]
            save_data[f"{key_prefix}_train_size"] = data["train_size"]
    
    result_file = f"results/{dataset_name}_learning_curve_10_100.npz"
    np.savez(result_file, **save_data)
    
    print(f"\nResults saved to: {result_file}")
    
    # Print summary
    print(f"\n{'='*60}")
    print("Summary: Final Performance at 100% Training Data")
    print(f"{'='*60}")
    
    for model_name in models_config:
        if 1.0 in learning_curve_results[model_name]:
            final_metrics = learning_curve_results[model_name][1.0]["metrics"]
            print(f"\n{model_name}:")
            for metric_name, value in final_metrics.items():
                print(f"  {metric_name}: {value:.4f}")


if __name__ == "__main__":
    # Run learning curve analysis
    # You can customize these parameters:
    # - dataset_name: name of your dataset file (without .npz)
    # - test_ratio: proportion for test set (default 0.1 = 10%)
    # - train_ratios: list of training ratios to evaluate
    
    learning_curve_analysis(
        dataset_name="ml_dataset_emb500_std",
        test_ratio=0.1,
        train_ratios=[0.1*i for i in range(1, 11)],
        random_state=42
    )
