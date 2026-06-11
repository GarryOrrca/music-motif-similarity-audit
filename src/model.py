"""Improved lightweight model for explainable motif similarity detection."""

from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression


def build_logistic_model(random_state: int = 42) -> Pipeline:
    """Build an interpretable linear model over musically meaningful features."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=random_state)),
    ])


def build_random_forest_model(random_state: int = 42) -> RandomForestClassifier:
    """Build a compact non-linear model for comparison and feature importance."""
    return RandomForestClassifier(
        n_estimators=120,
        max_depth=6,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=random_state,
    )
