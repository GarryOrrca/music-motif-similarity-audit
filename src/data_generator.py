"""Synthetic symbolic music dataset generator.

The dataset models short melodic motifs as sequences of MIDI pitches and note durations.
It creates paired motifs with labels indicating whether the second motif is a
plausible derivative of the first motif under transformations common in music:
transposition, rhythmic variation, ornamentation, and small melodic edits.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple
import json
import random

import numpy as np
import pandas as pd


PITCH_MIN = 55
PITCH_MAX = 79
DURATIONS = [0.25, 0.5, 1.0, 1.5]


@dataclass(frozen=True)
class Motif:
    """A compact symbolic representation of a monophonic melody fragment."""

    pitches: List[int]
    durations: List[float]

    def to_json(self) -> str:
        return json.dumps({"pitches": self.pitches, "durations": self.durations})


def _random_walk_motif(rng: random.Random, length: int) -> Motif:
    """Create a realistic short motif using stepwise movement plus occasional leaps."""
    start = rng.randint(60, 72)
    pitches = [start]
    for _ in range(length - 1):
        # Stepwise movement is more common than large leaps in many tonal melodies.
        step = rng.choices([-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5],
                           weights=[1, 1, 2, 5, 8, 2, 8, 5, 2, 1, 1])[0]
        next_pitch = min(PITCH_MAX, max(PITCH_MIN, pitches[-1] + step))
        pitches.append(next_pitch)
    durations = rng.choices(DURATIONS, weights=[2, 5, 6, 1], k=length)
    return Motif(pitches=pitches, durations=durations)


def _transpose(motif: Motif, rng: random.Random) -> Motif:
    shift = rng.choice([-7, -5, -3, 2, 4, 5, 7])
    pitches = [min(PITCH_MAX, max(PITCH_MIN, p + shift)) for p in motif.pitches]
    return Motif(pitches=pitches, durations=list(motif.durations))


def _rhythmic_variation(motif: Motif, rng: random.Random) -> Motif:
    durations = []
    for d in motif.durations:
        factor = rng.choices([0.5, 1.0, 1.5, 2.0], weights=[1, 8, 2, 1])[0]
        durations.append(float(min(2.0, max(0.25, d * factor))))
    return Motif(pitches=list(motif.pitches), durations=durations)


def _ornament(motif: Motif, rng: random.Random) -> Motif:
    pitches = list(motif.pitches)
    durations = list(motif.durations)
    if len(pitches) > 4:
        idx = rng.randrange(1, len(pitches) - 1)
        ornament_pitch = min(PITCH_MAX, max(PITCH_MIN, pitches[idx] + rng.choice([-1, 1, 2, -2])))
        pitches.insert(idx, ornament_pitch)
        durations.insert(idx, 0.25)
        # Keep sequence length fixed for easier modeling by removing a nearby note.
        remove_idx = rng.randrange(len(pitches))
        if len(pitches) > len(motif.pitches):
            pitches.pop(remove_idx)
            durations.pop(remove_idx)
    return Motif(pitches=pitches, durations=durations)


def _melodic_edit(motif: Motif, rng: random.Random) -> Motif:
    pitches = list(motif.pitches)
    n_edits = rng.randint(1, max(1, len(pitches) // 4))
    for _ in range(n_edits):
        idx = rng.randrange(len(pitches))
        pitches[idx] = min(PITCH_MAX, max(PITCH_MIN, pitches[idx] + rng.choice([-2, -1, 1, 2, 3, -3])))
    return Motif(pitches=pitches, durations=list(motif.durations))


def _make_similar(motif: Motif, rng: random.Random) -> Motif:
    """Apply one or more musical transformations to form a related motif."""
    transformed = motif
    operations = [_transpose, _rhythmic_variation, _melodic_edit, _ornament]
    for op in rng.sample(operations, k=rng.randint(1, 3)):
        transformed = op(transformed, rng)
    return transformed


def generate_dataset(n_pairs: int = 1200, seed: int = 42) -> pd.DataFrame:
    """Generate paired motif examples with binary similarity labels."""
    rng = random.Random(seed)
    rows = []
    for pair_id in range(n_pairs):
        length = rng.randint(8, 16)
        motif_a = _random_walk_motif(rng, length)
        label = 1 if pair_id < n_pairs // 2 else 0
        if label:
            motif_b = _make_similar(motif_a, rng)
            relation = "transformed_variant"
        else:
            motif_b = _random_walk_motif(rng, length)
            relation = "unrelated_motif"
        rows.append({
            "pair_id": pair_id,
            "motif_a": motif_a.to_json(),
            "motif_b": motif_b.to_json(),
            "label": label,
            "relation_type": relation,
        })
    df = pd.DataFrame(rows).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return df


def save_dataset(output_path: str | Path, n_pairs: int = 1200, seed: int = 42) -> Path:
    """Generate and save a CSV dataset."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_dataset(n_pairs=n_pairs, seed=seed)
    df.to_csv(output_path, index=False)
    return output_path


if __name__ == "__main__":
    save_dataset(Path("data") / "synthetic_motif_pairs.csv")
