"""Train and evaluate Word n-gram models (n=1..10) with Laplace add-1 smoothing and backoff."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from minicopilot.metrics import evaluate_predictions
from minicopilot.models.word_ngram import build_word_model, train_word_ngram_tables

DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"


def load_token_sequences(split_dir: Path) -> list[list[str]]:
    seqs: list[list[str]] = []
    for p in sorted(split_dir.glob("*.json")):
        rec = json.loads(p.read_text(encoding="utf-8"))
        seqs.append(rec["tokens"])
    return seqs


def main() -> int:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    print("[load] Loading tokenized train/test splits...")
    train_seqs = load_token_sequences(DATA_DIR / "train")
    test_seqs = load_token_sequences(DATA_DIR / "test")
    print(
        f"[load] Loaded {len(train_seqs)} train files, {len(test_seqs)} test files "
        f"in {time.perf_counter() - t0:.1f}s"
    )

    t1 = time.perf_counter()
    print("[train] Training word n-gram tables (n=1..10, Laplace add-1 + backoff)...")
    vocab_size, all_top_k, all_totals = train_word_ngram_tables(
        train_seqs, max_n=10, top_k=10, min_count_high_order=2
    )
    print(
        f"[train] Finished training in {time.perf_counter() - t1:.1f}s "
        f"(vocab_size={vocab_size:,})"
    )
    for k in range(1, 11):
        print(f"  order k={k:2d}: {len(all_top_k[k]):,} contexts")

    print("[eval] Evaluating n=1..10 on all test truncated positions...")
    results = []
    best_n = 1
    best_key = (-1.0, float("inf"))

    for n in range(1, 11):
        te = time.perf_counter()
        model = build_word_model(n, vocab_size, all_top_k, all_totals)

        def pred_iter():
            for seq in test_seqs:
                for i in range(1, len(seq)):
                    start = max(0, i - (n - 1))
                    yield model.predict_next_token(seq[start:i]), seq[i]

        res = evaluate_predictions(f"word_n{n}", pred_iter())
        elapsed = time.perf_counter() - te
        rec = res.to_dict()
        rec["n"] = n
        rec["eval_seconds"] = round(elapsed, 2)
        results.append(rec)
        print(
            f"  word   n={n:2d} | Top-1 Acc: {res.top1_accuracy * 100:6.2f}% | "
            f"Mean Levenshtein: {res.mean_levenshtein:6.3f} | ({elapsed:.1f}s)"
        )

        key = (res.top1_accuracy, -res.mean_levenshtein)
        if key > best_key:
            best_key = key
            best_n = n

    best_model = build_word_model(best_n, vocab_size, all_top_k, all_totals)
    best_model_path = ARTIFACTS_DIR / "best_word_model.pkl"
    best_model.save(best_model_path)

    out = {
        "vocab_size": vocab_size,
        "best_n": best_n,
        "best_model_path": str(best_model_path),
        "results": results,
    }
    (ARTIFACTS_DIR / "word_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[ok] Best word model: n={best_n} -> saved to {best_model_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
