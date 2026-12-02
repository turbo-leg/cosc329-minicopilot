"""Train and evaluate the AST model (tree-sitter-python) on top of the best Word n-gram model."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from minicopilot.metrics import evaluate_predictions
from minicopilot.models.ast_model import ASTCompletionModel, train_ast_path_tables
from minicopilot.models.word_ngram import WordNGramModel

DATA_DIR = PROJECT_ROOT / "data"
REPOS_DIR = PROJECT_ROOT / "repos"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"


def load_records(split_dir: Path) -> list[dict]:
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(split_dir.glob("*.json"))]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--max-test-positions",
        type=int,
        default=50000,
        help="Max test positions to evaluate (0 = all 700k+ positions). Uses deterministic stride across all test files.",
    )
    parser.add_argument("--alpha", type=float, default=0.35)
    parser.add_argument("--top-k", type=int, default=10)
    args = parser.parse_args()

    best_word_path = ARTIFACTS_DIR / "best_word_model.pkl"
    if not best_word_path.exists():
        print(f"[error] {best_word_path} not found. Run scripts/eval_word_ngrams.py first.")
        return 1

    t0 = time.perf_counter()
    print("[load] Loading best word model and train/test records...")
    word_model = WordNGramModel.load(best_word_path)
    train_records = load_records(DATA_DIR / "train")
    test_records = load_records(DATA_DIR / "test")
    print(f"[load] Loaded in {time.perf_counter() - t0:.1f}s (base word n={word_model.n})")

    t1 = time.perf_counter()
    print("[train] Parsing training files with tree-sitter-python and learning AST path tables...")
    path_counts, path_totals = train_ast_path_tables(train_records, REPOS_DIR)
    print(f"[train] Finished AST path training in {time.perf_counter() - t1:.1f}s")
    for d, tbl in sorted(path_counts.items()):
        print(f"  depth={d}: {len(tbl):,} AST paths")

    ast_model = ASTCompletionModel(
        word_model=word_model,
        path_counts=path_counts,
        path_totals=path_totals,
        alpha=args.alpha,
        top_k=args.top_k,
        reject_errors=True,
    )

    # Determine deterministic stride if max_test_positions > 0 so every test file is represented
    total_available = sum(max(0, len(r["tokens"]) - 1) for r in test_records)
    if args.max_test_positions > 0 and total_available > args.max_test_positions:
        stride = max(1, total_available // args.max_test_positions)
    else:
        stride = 1

    print(
        f"[eval] Evaluating AST model (and matched word baseline) with stride={stride} "
        f"(~{total_available // stride:,} positions across {len(test_records)} test files)..."
    )

    te = time.perf_counter()
    ast_pairs: list[tuple[str, str]] = []
    word_pairs: list[tuple[str, str]] = []
    used_ast_count = 0
    rejected_events = 0
    all_rejected_fallbacks = 0
    global_idx = 0

    for rec in test_records:
        src_path = REPOS_DIR / rec["rel_path"]
        if not src_path.exists():
            continue
        src_bytes = src_path.read_bytes()
        tokens: list[str] = rec["tokens"]
        spans: list[list[int]] = rec["spans"]

        for i in range(1, len(tokens)):
            global_idx += 1
            if stride > 1 and (global_idx % stride) != 0:
                continue
            start = max(0, i - (word_model.n - 1))
            tok_prefix = tokens[start:i]
            src_prefix = src_bytes[: spans[i - 1][1]]
            gold = tokens[i]

            w_pred = word_model.predict_next_token(tok_prefix)
            a_pred, meta = ast_model.predict_next_token(tok_prefix, src_prefix)

            word_pairs.append((w_pred, gold))
            ast_pairs.append((a_pred, gold))
            if meta.get("used_ast"):
                used_ast_count += 1
            if int(meta.get("rejected_count", 0)) > 0:
                rejected_events += 1
            if meta.get("fallback_all_rejected"):
                all_rejected_fallbacks += 1

    elapsed = time.perf_counter() - te
    word_res = evaluate_predictions(f"word_n{word_model.n}_matched", word_pairs)
    ast_res = evaluate_predictions(f"ast_on_word_n{word_model.n}", ast_pairs)

    print(
        f"  word_n{word_model.n} (matched) | Top-1 Acc: {word_res.top1_accuracy * 100:6.2f}% | "
        f"Mean Levenshtein: {word_res.mean_levenshtein:6.3f}"
    )
    print(
        f"  ast_model        | Top-1 Acc: {ast_res.top1_accuracy * 100:6.2f}% | "
        f"Mean Levenshtein: {ast_res.mean_levenshtein:6.3f} | ({elapsed:.1f}s)"
    )
    print(
        f"  AST stats: used_ast={used_ast_count:,}/{len(ast_pairs):,} "
        f"({100 * used_ast_count / max(1, len(ast_pairs)):.1f}%), "
        f"error_rejections={rejected_events:,}, all_rejected_fallbacks={all_rejected_fallbacks:,}"
    )

    ast_model_path = ARTIFACTS_DIR / "ast_model.pkl"
    ast_model.save(ast_model_path)

    out = {
        "base_word_n": word_model.n,
        "alpha": args.alpha,
        "top_k": args.top_k,
        "stride": stride,
        "eval_seconds": round(elapsed, 2),
        "ast_stats": {
            "used_ast_count": used_ast_count,
            "error_rejection_events": rejected_events,
            "all_rejected_fallbacks": all_rejected_fallbacks,
        },
        "matched_word_baseline": word_res.to_dict(),
        "ast_result": ast_res.to_dict(),
        "model_path": str(ast_model_path),
    }
    (ARTIFACTS_DIR / "ast_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[ok] Saved AST model to {ast_model_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
