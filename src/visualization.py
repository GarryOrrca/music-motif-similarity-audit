"""Plotting utilities for experiment outputs."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import pandas as pd


def plot_metric_comparison(metrics_df: pd.DataFrame, output_path: str | Path) -> Path:
    """Create a bar chart comparing core metrics across models."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plot_df = metrics_df.set_index("model")[["accuracy", "precision", "recall", "f1", "roc_auc"]]
    ax = plot_df.plot(kind="bar", figsize=(10, 5), rot=20)
    ax.set_ylim(0, 1.05)
    ax.set_title("Motif Similarity Detection: Model Comparison")
    ax.set_ylabel("Score")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()
    return output_path


def plot_feature_importance(feature_names, importances, output_path: str | Path) -> Path:
    """Plot feature importance values from the random forest model."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    imp_df = pd.DataFrame({"feature": feature_names, "importance": importances})
    imp_df = imp_df.sort_values("importance", ascending=True)
    ax = imp_df.plot(kind="barh", x="feature", y="importance", figsize=(8, 5), legend=False)
    ax.set_title("Feature Importance for Similarity Detection")
    ax.set_xlabel("Importance")
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()
    return output_path
