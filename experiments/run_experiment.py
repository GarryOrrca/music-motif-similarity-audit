"""Run the full reproducible experiment.

Usage:
    python experiments/run_experiment.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_generator import save_dataset
from src.preprocessing import extract_pair_features
from src.baseline import PitchGapThresholdBaseline
from src.model import build_logistic_model, build_random_forest_model
from src.evaluation import evaluate_classifier, compare_metric_tables
from src.visualization import plot_metric_comparison, plot_feature_importance


def main() -> None:
    data_dir = PROJECT_ROOT / "data"
    output_dir = PROJECT_ROOT / "outputs"
    data_path = data_dir / "synthetic_motif_pairs.csv"
    metrics_path = output_dir / "metrics.csv"
    chart_path = output_dir / "metric_comparison.png"
    importance_path = output_dir / "feature_importance.png"

    print("Generating synthetic symbolic-music motif dataset...")
    save_dataset(data_path, n_pairs=1200, seed=42)
    df = pd.read_csv(data_path)

    print("Extracting pairwise melodic, rhythmic, and contour features...")
    X, y = extract_pair_features(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    models = {
        "baseline_pitch_gap_threshold": PitchGapThresholdBaseline(),
        "improved_logistic_interval_rhythm": build_logistic_model(random_state=42),
        "improved_random_forest_feature_model": build_random_forest_model(random_state=42),
    }

    results = {}
    for name, model in models.items():
        print(f"Training and evaluating: {name}")
        model.fit(X_train, y_train)
        results[name] = evaluate_classifier(model, X_test, y_test)

    metrics_df = compare_metric_tables(results)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_df.to_csv(metrics_path, index=False)
    plot_metric_comparison(metrics_df, chart_path)

    rf_model = models["improved_random_forest_feature_model"]
    plot_feature_importance(X.columns, rf_model.feature_importances_, importance_path)

    print("\nExperiment complete. Metrics:")
    print(metrics_df.round(3).to_string(index=False))
    print(f"\nSaved dataset: {data_path}")
    print(f"Saved metrics: {metrics_path}")
    print(f"Saved charts: {chart_path}, {importance_path}")


if __name__ == "__main__":
    main()
