"""Aggregate letter, word, and AST evaluation results into artifacts/summary.json."""

from __future__ import annotations

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"


def main() -> int:
    letter = json.loads((ARTIFACTS_DIR / "letter_results.json").read_text(encoding="utf-8"))
    word = json.loads((ARTIFACTS_DIR / "word_results.json").read_text(encoding="utf-8"))
    ast_res = json.loads((ARTIFACTS_DIR / "ast_results.json").read_text(encoding="utf-8"))

    best_letter = next(r for r in letter["results"] if r["n"] == letter["best_n"])
    best_word = next(r for r in word["results"] if r["n"] == word["best_n"])
    ast_metric = ast_res["ast_result"]
    matched_word = ast_res["matched_word_baseline"]

    # Choose overall winner by Top-1 accuracy (tie-break by lower mean Levenshtein)
    ast_beats_word = (
        ast_metric["top1_accuracy"],
        -ast_metric["mean_levenshtein"],
    ) >= (
        matched_word["top1_accuracy"],
        -matched_word["mean_levenshtein"],
    )

    if ast_beats_word:
        winner_type = "ast"
        winner_label = f"AST + Word n={word['best_n']}"
        winner_metrics = ast_metric
    else:
        winner_type = "word"
        winner_label = f"Word n={word['best_n']}"
        winner_metrics = best_word

    summary = {
        "winner_type": winner_type,
        "winner_label": winner_label,
        "winner_metrics": winner_metrics,
        "letter_metrics": best_letter,
        "best_word_metrics": best_word,
        "ast_metrics": ast_metric,
        "ast_matched_word_baseline": matched_word,
    }
    out_path = ARTIFACTS_DIR / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=== Model Comparison Summary ===")
    print(
        f"Best Letter (n={letter['best_n']:2d})  | Top-1: {best_letter['top1_accuracy']*100:6.2f}% | "
        f"Mean Levenshtein: {best_letter['mean_levenshtein']:.3f}"
    )
    print(
        f"Best Word   (n={word['best_n']:2d})  | Top-1: {best_word['top1_accuracy']*100:6.2f}% | "
        f"Mean Levenshtein: {best_word['mean_levenshtein']:.3f}"
    )
    print(
        f"Word (AST subset)  | Top-1: {matched_word['top1_accuracy']*100:6.2f}% | "
        f"Mean Levenshtein: {matched_word['mean_levenshtein']:.3f}"
    )
    print(
        f"AST Reranker       | Top-1: {ast_metric['top1_accuracy']*100:6.2f}% | "
        f"Mean Levenshtein: {ast_metric['mean_levenshtein']:.3f}"
    )
    print(f"Selected Winner    : {winner_label} ({winner_type})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
