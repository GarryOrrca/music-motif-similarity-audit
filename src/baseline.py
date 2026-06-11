"""Baseline method for motif similarity classification."""

from __future__ import annotations

import numpy as np


class PitchGapThresholdBaseline:
    """A simple transparent baseline using aligned pitch difference.

    This intentionally weak baseline approximates a common naive approach:
    two motifs are similar when their absolute pitches are close. It performs
    poorly when a motif is transposed, which is why the improved model uses
    interval and contour features.
    """

    def __init__(self) -> None:
        self.threshold_: float | None = None

    def fit(self, X, y):
        values = X["avg_aligned_pitch_abs_diff"].to_numpy(dtype=float)
        labels = np.asarray(y)
        best_score = -1.0
        best_threshold = float(np.median(values))
        for threshold in np.linspace(values.min(), values.max(), 80):
            preds = (values <= threshold).astype(int)
            score = (preds == labels).mean()
            if score > best_score:
                best_score = score
                best_threshold = float(threshold)
        self.threshold_ = best_threshold
        return self

    def predict(self, X):
        if self.threshold_ is None:
            raise RuntimeError("Baseline model must be fitted before prediction.")
        values = X["avg_aligned_pitch_abs_diff"].to_numpy(dtype=float)
        return (values <= self.threshold_).astype(int)

    def predict_proba(self, X):
        if self.threshold_ is None:
            raise RuntimeError("Baseline model must be fitted before prediction.")
        values = X["avg_aligned_pitch_abs_diff"].to_numpy(dtype=float)
        # Convert distance to a soft score for ROC-AUC reporting.
        scores = 1.0 / (1.0 + values)
        return np.column_stack([1 - scores, scores])
