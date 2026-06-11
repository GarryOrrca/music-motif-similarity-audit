"""Basic tests for the research prototype."""

from src.data_generator import generate_dataset
from src.preprocessing import extract_pair_features
from src.baseline import PitchGapThresholdBaseline


def test_dataset_generation_shape_and_labels():
    df = generate_dataset(n_pairs=20, seed=7)
    assert len(df) == 20
    assert set(df["label"].unique()) == {0, 1}
    assert {"motif_a", "motif_b", "relation_type"}.issubset(df.columns)


def test_feature_extraction_has_expected_columns():
    df = generate_dataset(n_pairs=20, seed=8)
    X, y = extract_pair_features(df)
    assert len(X) == len(y) == 20
    assert "interval_cosine" in X.columns
    assert "duration_cosine" in X.columns
    assert "contour_edit_distance" in X.columns


def test_baseline_fit_predict():
    df = generate_dataset(n_pairs=40, seed=9)
    X, y = extract_pair_features(df)
    model = PitchGapThresholdBaseline().fit(X, y)
    preds = model.predict(X)
    assert len(preds) == len(y)
    assert set(preds).issubset({0, 1})
