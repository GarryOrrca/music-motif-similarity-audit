"""Evaluation utilities for binary motif similarity classification."""

from __future__ import annotations

from typing import Dict

import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix


def evaluate_classifier(model, X_test, y_test) -> Dict[str, float]:
    """Evaluate a fitted binary classifier using common classification metrics."""
    preds = model.predict(X_test)
    if hasattr(model, "predict_proba"):
        scores = model.predict_proba(X_test)[:, 1]
    else:
        scores = preds

    metrics = {
        "accuracy": accuracy_score(y_test, preds),
        "precision": precision_score(y_test, preds, zero_division=0),
        "recall": recall_score(y_test, preds, zero_division=0),
        "f1": f1_score(y_test, preds, zero_division=0),
    }
    try:
        metrics["roc_auc"] = roc_auc_score(y_test, scores)
    except ValueError:
        metrics["roc_auc"] = float("nan")

    tn, fp, fn, tp = confusion_matrix(y_test, preds).ravel()
    metrics.update({"true_negative": tn, "false_positive": fp, "false_negative": fn, "true_positive": tp})
    return {k: float(v) for k, v in metrics.items()}


def compare_metric_tables(results: Dict[str, Dict[str, float]]):
    """Convert a nested metric dictionary into rows for saving or printing."""
    import pandas as pd

    rows = []
    for model_name, metrics in results.items():
        row = {"model": model_name}
        row.update(metrics)
        rows.append(row)
    return pd.DataFrame(rows)
