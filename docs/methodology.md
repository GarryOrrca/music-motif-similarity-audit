# Methodology

## Objective

The objective is to build a laptop-runnable research prototype for explainable detection of potentially similar melodic motifs. The prototype treats motif similarity as a supervised binary classification task.

## Data design

The project uses synthetic symbolic data to avoid copyright, licensing, and privacy issues. Each motif contains:

- `pitches`: a sequence of MIDI pitch numbers.
- `durations`: a sequence of note durations represented as beat fractions.

Positive examples are created by applying transformations that commonly preserve recognizable musical identity:

- Transposition to another pitch level.
- Rhythmic variation.
- Ornamentation.
- Small melodic edits.

Negative examples are generated from unrelated random-walk melodic motifs. The random-walk generator favors stepwise motion while allowing occasional leaps, which makes the data more musically plausible than independent random notes.

## Feature engineering

The improved models use interpretable symbolic features:

- Mean pitch gap.
- Pitch range gap.
- Average aligned absolute pitch difference.
- Interval cosine similarity.
- Melodic contour cosine similarity.
- Duration cosine similarity.
- Interval edit distance.
- Contour edit distance.
- Motif length gap.

The key design choice is **transposition-aware representation**. Absolute pitches can change under transposition, but interval patterns and contours often remain informative. This makes the improved model more musically meaningful than a naive pitch-gap baseline.

## Baseline model

The baseline is a threshold model over aligned absolute pitch difference. It is intentionally simple and transparent. It represents a naive screening approach: motifs are similar when their notes are close in pitch. This approach is expected to fail on transposed motifs, which are common in music.

## Improved models

The repository includes two improved models:

1. Logistic regression over engineered symbolic features. This model is lightweight and interpretable.
2. Random forest over the same features. This model can capture non-linear relationships and provides feature importance values.

Both models use scikit-learn and run quickly on a normal laptop.

## Evaluation

The dataset is split into training and testing partitions with stratified sampling. The experiment reports:

- Accuracy.
- Precision.
- Recall.
- F1 score.
- ROC-AUC.
- Confusion-matrix counts.

Precision is relevant when the goal is to avoid overwhelming reviewers with false alerts. Recall is relevant when the goal is to avoid missing potentially related motifs. F1 provides a balanced measure.

## Reproducibility

The generator and train/test split use fixed random seeds. Running the command below recreates the dataset, trains all models, saves metrics, and produces visualizations:

```bash
python experiments/run_experiment.py
```
