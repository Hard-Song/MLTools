from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
from sklearn.manifold import TSNE


class DataAnalyzer:
    """
    Visualization utilities using matplotlib and seaborn:
    - Horizontal comparison bar chart for multiple models and metrics
    - Radar chart for metrics per model
    - Confusion matrix
    - t-SNE scatter for 2D embedding, colored by labels
    """

    def plot_bar_comparison(self, metrics: Dict[str, Dict[str, float]], figsize=(8, 5)) -> None:
        if not metrics:
            print("No metrics to plot.")
            return
        models = list(metrics.keys())
        metric_names = list(next(iter(metrics.values())).keys())
        num_metrics = len(metric_names)

        # Create grouped bar chart
        x = np.arange(len(models))
        width = 0.8 / num_metrics

        plt.figure(figsize=figsize)
        for i, mname in enumerate(metric_names):
            vals = [metrics[mdl][mname] for mdl in models]
            plt.bar(x + i * width, vals, width=width, label=mname)
        plt.xticks(x + width * (num_metrics - 1) / 2, models, rotation=0)
        plt.ylabel("Score")
        plt.title("Model Metrics Comparison")
        plt.ylim(0.0, 1.0)
        plt.legend()
        plt.tight_layout()
        plt.show()

    def plot_radar(self, metrics: Dict[str, Dict[str, float]], model_name: str, figsize=(6, 6)) -> None:
        if model_name not in metrics:
            print(f"Model '{model_name}' not found in metrics.")
            return
        vals = list(metrics[model_name].values())
        labels = list(metrics[model_name].keys())
        num_vars = len(labels)

        # Radar setup
        angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
        vals = vals + vals[:1]
        angles = angles + angles[:1]

        fig = plt.figure(figsize=figsize)
        ax = fig.add_subplot(111, polar=True)
        ax.plot(angles, vals, linewidth=2)
        ax.fill(angles, vals, alpha=0.25)
        ax.set_thetagrids(np.degrees(angles[:-1]), labels)
        ax.set_title(f"Radar - {model_name}")
        ax.set_ylim(0.0, 1.0)
        plt.tight_layout()
        plt.show()

    def plot_confusion(self, y_true: np.ndarray, y_pred: np.ndarray, labels: Optional[list] = None, figsize=(6, 5)) -> None:
        cm = confusion_matrix(y_true, y_pred, labels=labels)
        plt.figure(figsize=figsize)
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
        plt.xlabel("Predicted")
        plt.ylabel("True")
        plt.title("Confusion Matrix")
        plt.tight_layout()
        plt.show()

    def plot_tsne(self, X: np.ndarray, labels: np.ndarray, title: str = "t-SNE", figsize=(7, 6), random_state: int = 42) -> None:
        tsne = TSNE(n_components=2, random_state=random_state, init="pca")
        emb = tsne.fit_transform(X)
        plt.figure(figsize=figsize)
        sns.scatterplot(x=emb[:, 0], y=emb[:, 1], hue=labels, palette="tab10", legend="full")
        plt.title(title)
        plt.tight_layout()
        plt.show()
