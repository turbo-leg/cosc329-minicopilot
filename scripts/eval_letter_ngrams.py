"""Train and evaluate Letter n-gram models (n=1..10) on data/train and data/test."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from minicopilot.metrics import evaluate_predictions
from minicopilot.models.letter_ngram import (
    TOKEN_DELIM,
    build_letter_model,
    train_letter_ngram_tables,
)
from minicopilot.tokenizer import join_tokens_for_chars

DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"


def load_token_sequences(split_dir: Path) -> list[list[str]]:
    seqs: list[list[str]] = []
    for p in sorted(split_dir.glob("*.json")):
        rec = json.loads(p.read_text(encoding="utf-8"))
        seqs.append(rec["tokens"])
    return seqs


def iter_test_char_prefixes(test_seqs: list[list[str]], max_ctx: int = 9):
    """Yield (trailing_char_prefix, gold_token) at every truncated token position."""
    for seq in test_seqs:
        if len(seq) < 2:
            continue
        # Incrementally maintain trailing char buffer so we don't re-join on every token
        buf = seq[0] + TOKEN_DELIM
        for i in range(1, len(seq)):
            gold = seq[i]
            yield buf[-max_ctx:], gold
            buf = (buf + gold + TOKEN_DELIM)[-max_ctx:]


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
    print("[train] Training letter n-gram tables for n=1..10...")
    all_best_next, all_best_nonspace = train_letter_ngram_tables(train_seqs, max_n=10, min_count=2)
    print(f"[train] Finished training in {time.perf_counter() - t1:.1f}s")
    for k in range(1, 11):
        print(f"  order k={k:2d}: {len(all_best_next[k]):,} contexts")

    # Pre-materialize (prefix, gold) pairs once for fast repeated evaluation across n=1..10
    print("[eval] Evaluating n=1..10 on all test truncated positions...")
    test_pairs = list(iter_test_char_prefixes(test_seqs, max_ctx=9))
    print(f"[eval] Total test positions: {len(test_pairs):,}")

    results = []
    best_n = 1
    best_key = (-1.0, float("inf"))

    for n in range(1, 11):
        te = time.perf_counter()
        model = build_letter_model(n, all_best_next, all_best_nonspace)
        ctx_len = n - 1

        def pred_iter():
            for char_prefix, gold in test_pairs:
                prefix = char_prefix[-ctx_len:] if ctx_len > 0 else ""
                yield model.predict_next_token_from_chars(prefix), gold

        res = evaluate_predictions(f"letter_n{n}", pred_iter())
        elapsed = time.perf_counter() - te
        rec = res.to_dict()
        rec["n"] = n
        rec["eval_seconds"] = round(elapsed, 2)
        results.append(rec)
        print(
            f"  letter n={n:2d} | Top-1 Acc: {res.top1_accuracy * 100:6.2f}% | "
            f"Mean Levenshtein: {res.mean_levenshtein:6.3f} | ({elapsed:.1f}s)"
        )

        key = (res.top1_accuracy, -res.mean_levenshtein)
        if key > best_key:
            best_key = key
            best_n = n

    best_model = build_letter_model(best_n, all_best_next, all_best_nonspace)
    best_model_path = ARTIFACTS_DIR / "best_letter_model.pkl"
    best_model.save(best_model_path)

    out = {
        "best_n": best_n,
        "best_model_path": str(best_model_path),
        "results": results,
    }
    (ARTIFACTS_DIR / "letter_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[ok] Best letter model: n={best_n} -> saved to {best_model_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
