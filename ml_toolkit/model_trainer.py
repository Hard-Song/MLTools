from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC, SVR
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from ml_toolkit.dnn import DNNClassifier, DNNRegressor

# Optional imports for XGBoost and CatBoost
try:
    from xgboost import XGBClassifier  # type: ignore
    HAS_XGB = True
except Exception:
    HAS_XGB = False

try:
    from catboost import CatBoostClassifier  # type: ignore
    HAS_CAT = True
except Exception:
    HAS_CAT = False

try:
    from lightgbm import LGBMClassifier, LGBMRegressor  # type: ignore
    HAS_LGBM = True
except Exception:
    HAS_LGBM = False


@dataclass
class PredictResult:
    """Prediction result containing predicted labels and probabilities."""
    y_pred: np.ndarray  # Predicted labels
    y_proba: Optional[np.ndarray] = None  # Predicted probabilities (for classification)


class ModelTrainer:
    """
    Simplified trainer that only trains and predicts.
    Cross-validation logic should be handled externally.
    """

    def __init__(self, model_name: str, model_params: Optional[Dict] = None) -> None:
        """
        Initialize trainer with a single model.
        
        Parameters
        ----------
        model_name : str
            Classification: 'logreg', 'svm', 'nb', 'dt', 'rf', 'xgboost', 'catboost', 'lgbm', 'dnn'
            Regression: 'svm_reg', 'dt_reg', 'rf_reg', 'xgboost_reg', 'catboost_reg', 'lgbm_reg', 'dnn_reg'
        model_params : Optional[Dict]
            Parameters for the model
        """
        self.model_name = model_name.lower()
        self.model_params = model_params or {}
        self.model = None
        self._X_val = None
        self._y_val = None

    def _build_model(self) -> object:
        """Build model based on model_name and model_params."""
        name = self.model_name
        params = self.model_params
        
        # Classification models
        if name == "svm":
            return SVC(**params)
        if name == "nb":
            return GaussianNB(**params)
        if name == "logreg":
            return LogisticRegression(**params)
        if name == "dt":
            return DecisionTreeClassifier(**params)
        if name == "rf":
            return RandomForestClassifier(**params)
        if name == "xgboost":
            if not HAS_XGB:
                raise ImportError("XGBoost is not installed")
            return XGBClassifier(**params)
        if name == "catboost":
            if not HAS_CAT:
                raise ImportError("CatBoost is not installed")
            return CatBoostClassifier(**params)
        if name == "lgbm":
            if not HAS_LGBM:
                raise ImportError("LightGBM is not installed")
            return LGBMClassifier(**params)
        if name == "dnn":
            return DNNClassifier(**params)
        
        # Regression models
        if name == "svm_reg":
            return SVR(**params)
        if name == "dt_reg":
            return DecisionTreeRegressor(**params)
        if name == "rf_reg":
            return RandomForestRegressor(**params)
        if name == "xgboost_reg":
            if not HAS_XGB:
                raise ImportError("XGBoost is not installed")
            from xgboost import XGBRegressor  # type: ignore
            return XGBRegressor(**params)
        if name == "catboost_reg":
            if not HAS_CAT:
                raise ImportError("CatBoost is not installed")
            from catboost import CatBoostRegressor  # type: ignore
            return CatBoostRegressor(**params)
        if name == "lgbm_reg":
            if not HAS_LGBM:
                raise ImportError("LightGBM is not installed")
            return LGBMRegressor(**params)
        if name == "dnn_reg":
            return DNNRegressor(**params)
        
        raise ValueError(f"Unknown model name: {name}")

    def set_validation_data(self, X_val: np.ndarray, y_val: np.ndarray) -> None:
        """Store validation data for models that require it (e.g., DNN)."""
        self._X_val = X_val
        self._y_val = y_val

    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        """
        Train the model on training data.
        
        Parameters
        ----------
        X_train : np.ndarray
            Training features
        y_train : np.ndarray
            Training labels
        """
        self.model = self._build_model()
        
        # DNN (classification and regression) requires validation data for early stopping
        if self.model_name in ["dnn", "dnn_reg"] and self._X_val is not None and self._y_val is not None:
            self.model.fit(X_train, y_train, X_val=self._X_val, y_val=self._y_val)
        else:
            self.model.fit(X_train, y_train)
    
    def predict(self, X_test: np.ndarray) -> PredictResult:
        """
        Predict labels and probabilities for test data.
        
        Parameters
        ----------
        X_test : np.ndarray
            Test features
            
        Returns
        -------
        PredictResult
            Prediction result containing predicted labels and probabilities (if available)
        """
        if self.model is None:
            raise RuntimeError("Model not trained yet. Call train() first.")
        
        y_pred = self.model.predict(X_test)
        y_proba = None
        
        # Try to get probability predictions for classification models
        if hasattr(self.model, 'predict_proba'):
            try:
                y_proba = self.model.predict_proba(X_test)
            except Exception:
                pass
        
        return PredictResult(y_pred=y_pred, y_proba=y_proba)
    
    def get_model(self) -> object:
        """Return the fitted model."""
        return self.model
