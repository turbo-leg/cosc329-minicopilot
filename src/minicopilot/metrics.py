"""Evaluation metrics for COSC 329 Mini-Copilot.

Exactly two metrics:
1. Top-1 accuracy.
2. Mean Levenshtein edit distance.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from rapidfuzz.distance import Levenshtein


def levenshtein_distance(a: str, b: str) -> int:
    """Compute exact character-level Levenshtein edit distance between two strings."""
    return int(Levenshtein.distance(a, b))


@dataclass(frozen=True)
class EvalResult:
    model_name: str
    total_predictions: int
    top1_accuracy: float
    mean_levenshtein: float

    def to_dict(self) -> dict[str, str | int | float]:
        return {
            "model_name": self.model_name,
            "total_predictions": self.total_predictions,
            "top1_accuracy": round(self.top1_accuracy, 6),
            "mean_levenshtein": round(self.mean_levenshtein, 6),
        }


def evaluate_predictions(
    model_name: str,
    pairs: Iterable[tuple[str, str]],
) -> EvalResult:
    """Compute Top-1 accuracy and Mean Levenshtein edit distance over (predicted, gold) pairs."""
    total = 0
    correct = 0
    total_dist = 0

    for pred, gold in pairs:
        total += 1
        if pred == gold:
            correct += 1
        else:
            total_dist += levenshtein_distance(pred, gold)

    if total == 0:
        return EvalResult(model_name, 0, 0.0, 0.0)

    return EvalResult(
        model_name=model_name,
        total_predictions=total,
        top1_accuracy=correct / total,
        mean_levenshtein=total_dist / total,
    )
