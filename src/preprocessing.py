"""Preprocessing and feature extraction for symbolic melodic motifs."""

from __future__ import annotations

import json
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


def parse_motif(motif_json: str) -> Dict[str, List[float]]:
    """Parse a motif JSON string from the CSV dataset."""
    motif = json.loads(motif_json)
    return {"pitches": list(map(int, motif["pitches"])), "durations": list(map(float, motif["durations"]))}


def intervals(pitches: List[int]) -> np.ndarray:
    """Return interval sequence; invariant to absolute transposition."""
    if len(pitches) < 2:
        return np.array([], dtype=float)
    return np.diff(np.array(pitches, dtype=float))


def contour(pitches: List[int]) -> np.ndarray:
    """Return melodic contour signs: -1 falling, 0 repeated, +1 rising."""
    return np.sign(intervals(pitches))


def normalized_durations(durations: List[float]) -> np.ndarray:
    """Normalize durations by total motif duration."""
    arr = np.array(durations, dtype=float)
    total = arr.sum()
    if total <= 0:
        return arr
    return arr / total


def pad_or_trim(arr: np.ndarray, size: int) -> np.ndarray:
    """Pad or trim a one-dimensional array to a fixed length."""
    out = np.zeros(size, dtype=float)
    length = min(size, len(arr))
    if length:
        out[:length] = arr[:length]
    return out


def cosine_similarity_safe(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity with safe handling for all-zero vectors."""
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


def edit_distance(seq_a: List[int], seq_b: List[int]) -> int:
    """Simple Levenshtein distance for short symbolic sequences."""
    m, n = len(seq_a), len(seq_b)
    dp = np.zeros((m + 1, n + 1), dtype=int)
    dp[:, 0] = np.arange(m + 1)
    dp[0, :] = np.arange(n + 1)
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = 0 if seq_a[i - 1] == seq_b[j - 1] else 1
            dp[i, j] = min(dp[i - 1, j] + 1, dp[i, j - 1] + 1, dp[i - 1, j - 1] + cost)
    return int(dp[m, n])


def extract_pair_features(df: pd.DataFrame, vector_size: int = 20) -> Tuple[pd.DataFrame, pd.Series]:
    """Create feature matrix for pairwise motif similarity classification."""
    rows = []
    for _, row in df.iterrows():
        a = parse_motif(row["motif_a"])
        b = parse_motif(row["motif_b"])

        int_a = intervals(a["pitches"])
        int_b = intervals(b["pitches"])
        cont_a = contour(a["pitches"])
        cont_b = contour(b["pitches"])
        dur_a = normalized_durations(a["durations"])
        dur_b = normalized_durations(b["durations"])

        int_vec_a = pad_or_trim(int_a, vector_size)
        int_vec_b = pad_or_trim(int_b, vector_size)
        cont_vec_a = pad_or_trim(cont_a, vector_size)
        cont_vec_b = pad_or_trim(cont_b, vector_size)
        dur_vec_a = pad_or_trim(dur_a, vector_size)
        dur_vec_b = pad_or_trim(dur_b, vector_size)

        pitch_a = np.array(a["pitches"], dtype=float)
        pitch_b = np.array(b["pitches"], dtype=float)
        min_len = min(len(pitch_a), len(pitch_b))
        pitch_abs_diff = np.abs(pitch_a[:min_len] - pitch_b[:min_len]) if min_len else np.array([0.0])

        features = {
            "pitch_mean_gap": float(abs(np.mean(pitch_a) - np.mean(pitch_b))),
            "pitch_range_gap": float(abs(np.ptp(pitch_a) - np.ptp(pitch_b))),
            "avg_aligned_pitch_abs_diff": float(np.mean(pitch_abs_diff)),
            "interval_cosine": cosine_similarity_safe(int_vec_a, int_vec_b),
            "contour_cosine": cosine_similarity_safe(cont_vec_a, cont_vec_b),
            "duration_cosine": cosine_similarity_safe(dur_vec_a, dur_vec_b),
            "interval_edit_distance": edit_distance(list(np.round(int_a).astype(int)), list(np.round(int_b).astype(int))),
            "contour_edit_distance": edit_distance(list(cont_a.astype(int)), list(cont_b.astype(int))),
            "length_gap": abs(len(a["pitches"]) - len(b["pitches"])),
        }
        rows.append(features)

    X = pd.DataFrame(rows)
    y = df["label"].astype(int)
    return X, y
