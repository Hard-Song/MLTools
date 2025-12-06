from __future__ import annotations

from dataclasses import dataclass
from typing import Generator, Iterable, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, KFold, train_test_split


@dataclass
class DataSplitsConfig:
    test_size: float = 0.2
    n_splits: Optional[int] = None  # If set (>=2), use K-Fold; else train/val split
    shuffle: bool = True
    random_state: Optional[int] = None
    stratify: bool = True  # Only used when classification labels are present


class DataLoader:
    """
    Load tabular data and yield (X, y) pairs with options for shuffling,
    deterministic random seeds, and either train/val split or n-fold splitting.

    Supports:
    - CSV file path
    - Pandas DataFrame

    Parameters
    ----------
    data : Union[str, pd.DataFrame]
        CSV file path or DataFrame containing features and target column.
    target_col : str
        Name of the target/label column.
    features : Optional[List[str]]
        List of feature column names. If None, all columns except target are used.
    config : Optional[DataSplitsConfig]
        Configuration for splitting.
    """

    def __init__(
        self,
        data: Union[str, pd.DataFrame],
        target_col: str,
        features: Optional[List[str]] = None,
        config: Optional[DataSplitsConfig] = None,
    ) -> None:
        self.target_col = target_col
        self.features = features
        self.config = config or DataSplitsConfig()

        if isinstance(data, str):
            df = pd.read_csv(data)
        elif isinstance(data, pd.DataFrame):
            df = data.copy()
        else:
            raise TypeError("data must be a CSV path or a pandas DataFrame")

        if self.config.shuffle:
            df = df.sample(frac=1.0, random_state=self.config.random_state).reset_index(drop=True)

        if self.features is None:
            self.features = [c for c in df.columns if c != self.target_col]

        # Extract X, y
        X = df[self.features].to_numpy()
        y = df[self.target_col].to_numpy()

        self._X = X
        self._y = y
        self._df = df

    def load(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return the full feature matrix X and label vector y."""
        return self._X, self._y

    def is_classification(self) -> bool:
        """Heuristic: treat as classification if y has <= 50 unique values and dtype is not float."""
        y = self._y
        if np.issubdtype(y.dtype, np.floating):
            return False
        unique = np.unique(y)
        return len(unique) <= 50

    def splits(self) -> Generator[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], None, None]:
        """
        Yield (X_train, X_val, y_train, y_val) according to config.
        - If n_splits is None or <2: use train/val split
        - Else: use KFold/StratifiedKFold
        """
        X, y = self._X, self._y
        cfg = self.config

        if not cfg.n_splits or cfg.n_splits < 2:
            stratify = y if (cfg.stratify and self.is_classification()) else None
            X_tr, X_val, y_tr, y_val = train_test_split(
                X,
                y,
                test_size=cfg.test_size,
                random_state=cfg.random_state,
                stratify=stratify,
            )
            yield X_tr, X_val, y_tr, y_val
            return

        # K-Fold splitting
        if cfg.stratify and self.is_classification():
            kf = StratifiedKFold(n_splits=cfg.n_splits, shuffle=cfg.shuffle, random_state=cfg.random_state)
        else:
            kf = KFold(n_splits=cfg.n_splits, shuffle=cfg.shuffle, random_state=cfg.random_state)

        for train_idx, val_idx in kf.split(X, y if isinstance(kf, StratifiedKFold) else None):
            yield X[train_idx], X[val_idx], y[train_idx], y[val_idx]
