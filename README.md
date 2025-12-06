## Machine Learning Toolkit

### Supported Models
- **Classification**: `logreg`, `svm`, `nb`, `dt`, `rf`, `xgboost`, `catboost`, `lgbm`, `dnn`
- **Regression**: `svm_reg`, `dt_reg`, `rf_reg`, `xgboost_reg`, `catboost_reg`, `lgbm_reg`, `dnn_reg`

Model names ending with `_reg` indicate regression variants. Deep models use PyTorch with early stopping and optional model saving.

### Tasks
- **Multi-class classification (n-fold CV)**: `run_ml.py`
- **Regression (n-fold CV)**: `run_ml_regression.py`
- **Learning curve analysis**: `run_learning_curve.py`

### Overview
This repo provides a minimal, extensible ML toolkit for high-dimensional tabular data. Core modules live in `ml_toolkit/`:
- `data_loader.py`: unified data loading and splitting via `DataLoader` and `DataSplitsConfig` (train/val split or K/StratifiedK-Fold).
- `model_trainer.py`: single `ModelTrainer` for training and prediction across both classification and regression, including DNN.
- `dnn.py`: `DNNClassifier` and `DNNRegressor` with early stopping, learning-rate scheduling, and optional `save_path`.
- `analysis.py`: helper utilities for dataset inspection.

Scripts demonstrate end-to-end pipelines with metrics and result persistence.

### Requirements
- Python >= 3.12
- Dependencies are managed with `uv` (see `uv.toml`, `uv.lock`).
- PyTorch is required for DNN but not listed in `pyproject.toml`. Install it following the official guidance for your platform.

### Setup
```bash
uv sync
```
This will create the environment and install packages defined in `pyproject.toml`. If using DNN, install PyTorch separately.

### Data Format
Place your dataset as `dataset/<name>.npz` containing:
- `X`: `numpy.ndarray` of shape `(n_samples, n_features)`
- `y`: `numpy.ndarray` labels (classification) or continuous targets (regression)

Example: a 500-dimensional feature dataset: `X.shape = (N, 500)` and matching `y`.

### Usage
- **Classification (n-fold CV)**
  1. Edit `run_ml.py` and set `dataset_name` (default: `"TCGA_rt4_data"`).
  2. Run:
     ```bash
     uv run python run_ml.py
     ```
  Prints per-fold metrics (accuracy, precision, recall, F1, AUC) and saves per-model predictions and metrics.

- **Regression (n-fold CV)**
  1. Edit `run_ml_regression.py` and set `dataset_name`.
  2. Run:
     ```bash
     uv run python run_ml_regression.py
     ```
  Prints per-fold metrics (MSE, RMSE, MAE, R2) and saves outputs.

- **Learning Curve Analysis**
  1. Optionally edit parameters in `run_learning_curve.py` (`dataset_name`, `test_ratio`, `train_ratios`, `random_state`).
  2. Run:
     ```bash
     uv run python run_learning_curve.py
     ```
  Evaluates performance across increasing training sizes with a fixed test split and saves consolidated results.

### Results & Outputs
- Trained DNN weights saved under `model_weights/` when `save_path` is provided per fold.
- Aggregated outputs saved under `results/` as `.npz` (e.g., `*_classification.npz`, `*_regression.npz`, `*_learning_curve.npz`).

### Notebooks
- `ml_results.ipynb`: analyze saved metrics and predictions.
- `tsne.ipynb`: visualize embeddings or feature spaces.

### Notes & Tips
- **Model selection**: classification vs regression is determined by model name; regression uses the `_reg` suffix.
- **DNN validation**: `ModelTrainer.set_validation_data(X_val, y_val)` enables early stopping for `dnn`/`dnn_reg`.
- **Optional libraries**: XGBoost, CatBoost, LightGBM are included in `pyproject.toml`; CatBoost avoids creating `catboost_info` via `allow_writing_files=False`.
- **Device**: DNN uses GPU if available; otherwise CPU.
- **Mirrors**: `uv.toml` points to an Aliyun PyPI mirror to speed installs.
