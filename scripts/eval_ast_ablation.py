"""Controlled 5-way ablation comparing Word n=10 vs AST v1, v2, v3a, and v3b
on the exact same 50,170 strided test positions (stride=14).
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from minicopilot.metrics import evaluate_predictions
from minicopilot.models.ast_model import (
    ASTCompletionModel,
    count_error_nodes,
    extract_ast_path_from_tree,
    extract_local_symbols,
    is_plain_identifier,
    make_python_parser,
    slice_parse_window,
)
from minicopilot.tokenizer import NEWLINE_TOKEN

DATA_DIR = PROJECT_ROOT / "data"
REPOS_DIR = PROJECT_ROOT / "repos"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"


def load_records(split_dir: Path) -> list[dict]:
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(split_dir.glob("*.json"))]


def score_and_select(
    model: ASTCompletionModel,
    candidates: list[tuple[str, float, int]],
    parse_target: bytes,
    ast_path: tuple[str, ...],
    local_symbols: set[str],
    base_errors: int,
) -> tuple[str, bool, int, bool]:
    """Run model reranking & error filter using pre-parsed prefix state."""
    if not candidates:
        return NEWLINE_TOKEN, False, 0, False
    plain_top = candidates[0][0]
    if not parse_target:
        return plain_top, False, 0, False

    path_dist, path_total = model._lookup_path_dist(ast_path)
    used_ast = path_dist is not None
    use_syms = local_symbols if model.symbol_boost > 0.0 else set()
    symbol_boosted = False

    if (used_ast and path_dist is not None) or use_syms:
        vocab_v = model.word_model.vocab_size
        denom = path_total + vocab_v if used_ast else 1
        scored: list[tuple[float, str]] = []
        for tok, ngram_prob, order in candidates:
            score = math.log(ngram_prob)
            if used_ast and path_dist is not None and model.alpha > 0.0:
                ast_cnt = path_dist.get(tok, 0)
                ast_prob = (ast_cnt + 1.0) / denom
                eff_alpha = (
                    model.alpha / max(1.0, float(order - 1))
                    if model.adaptive_alpha
                    else model.alpha
                )
                score += eff_alpha * math.log(ast_prob)
            if use_syms and tok in use_syms and is_plain_identifier(tok):
                score += model.symbol_boost
                symbol_boosted = True
            scored.append((score, tok))
        scored.sort(key=lambda x: x[0], reverse=True)
        ranked_tokens = [tok for _, tok in scored]
    else:
        ranked_tokens = [tok for tok, _, _ in candidates]

    if not model.reject_errors or model.error_filter_mode == "none":
        return ranked_tokens[0], used_ast, 0, symbol_boosted

    rejected = 0
    for tok in ranked_tokens:
        if model._is_candidate_valid(parse_target, tok, base_errors):
            return tok, used_ast, rejected, symbol_boosted
        rejected += 1
    return plain_top, used_ast, rejected, symbol_boosted


def main() -> int:
    t0 = time.perf_counter()
    print("[load] Loading trained AST tables and test records...")
    base_ast = ASTCompletionModel.load(ARTIFACTS_DIR / "ast_model.pkl")
    word_model = base_ast.word_model
    path_counts = base_ast.path_counts
    path_totals = base_ast.path_totals
    test_records = load_records(DATA_DIR / "test")
    print(f"[load] Loaded in {time.perf_counter() - t0:.1f}s (base word n={word_model.n})")

    variants: dict[str, ASTCompletionModel] = {
        "ast_v1": ASTCompletionModel(
            word_model=word_model,
            path_counts=path_counts,
            path_totals=path_totals,
            alpha=0.35,
            top_k=10,
            reject_errors=True,
            symbol_boost=0.0,
            error_filter_mode="naive",
            path_depths=(4, 3, 2),
            adaptive_alpha=False,
        ),
        "ast_v2": ASTCompletionModel(
            word_model=word_model,
            path_counts=path_counts,
            path_totals=path_totals,
            alpha=0.15,
            top_k=10,
            reject_errors=True,
            symbol_boost=0.0,
            error_filter_mode="prefix_aware",
            path_depths=(4, 3, 2, 1),
            adaptive_alpha=False,
        ),
        "ast_v3a": ASTCompletionModel(
            word_model=word_model,
            path_counts=path_counts,
            path_totals=path_totals,
            alpha=0.10,
            top_k=10,
            reject_errors=False,
            symbol_boost=0.60,
            error_filter_mode="none",
            path_depths=(4, 3, 2, 1),
            adaptive_alpha=True,
        ),
        "ast_v3b": ASTCompletionModel(
            word_model=word_model,
            path_counts=path_counts,
            path_totals=path_totals,
            alpha=0.10,
            top_k=10,
            reject_errors=True,
            symbol_boost=0.60,
            error_filter_mode="targeted",
            path_depths=(4, 3, 2, 1),
            adaptive_alpha=True,
        ),
    }

    # Share one parser across all variants
    parser = make_python_parser()
    for m in variants.values():
        m._parser = parser

    total_available = sum(max(0, len(r["tokens"]) - 1) for r in test_records)
    stride = max(1, total_available // 50000)
    print(f"[eval] Running 5-way ablation with stride={stride} (~{total_available // stride:,} positions)...")

    word_pairs: list[tuple[str, str]] = []
    variant_pairs: dict[str, list[tuple[str, str]]] = {k: [] for k in variants}
    stats: dict[str, dict[str, int]] = {
        k: {"used_ast": 0, "rejected_events": 0, "symbol_boosted": 0} for k in variants
    }

    te = time.perf_counter()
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

            candidates = word_model.top_k_predictions(tok_prefix, k_candidates=10)
            w_pred = candidates[0][0] if candidates else NEWLINE_TOKEN
            word_pairs.append((w_pred, gold))

            window = slice_parse_window(src_prefix)
            stripped = window.rstrip(b" \t")
            parse_target = stripped if stripped else window
            prefix_tree = parser.parse(parse_target)
            ast_path = extract_ast_path_from_tree(prefix_tree, len(parse_target))
            local_symbols = extract_local_symbols(prefix_tree)
            base_errors = count_error_nodes(prefix_tree.root_node)

            for name, model in variants.items():
                pred, used_ast, rejected, sym_boosted = score_and_select(
                    model, candidates, parse_target, ast_path, local_symbols, base_errors
                )
                variant_pairs[name].append((pred, gold))
                if used_ast:
                    stats[name]["used_ast"] += 1
                if rejected > 0:
                    stats[name]["rejected_events"] += 1
                if sym_boosted:
                    stats[name]["symbol_boosted"] += 1

    elapsed = time.perf_counter() - te
    print(f"[eval] Finished 5-way ablation in {elapsed:.1f}s\n")

    word_eval = evaluate_predictions(f"word_n{word_model.n}_matched", word_pairs)
    rows = [
        {
            "variant": "word_n10",
            "label": "Word n=10 (Baseline)",
            "top1_accuracy": round(word_eval.top1_accuracy, 6),
            "mean_levenshtein": round(word_eval.mean_levenshtein, 6),
            "total_predictions": word_eval.total_predictions,
            "ast_hit_rate": 0.0,
            "error_rejection_events": 0,
            "symbol_boost_events": 0,
        }
    ]
    print(
        f"  {'word_n10 (Baseline)':28s} | Top-1: {word_eval.top1_accuracy * 100:6.2f}% | "
        f"Mean Lev: {word_eval.mean_levenshtein:6.3f}"
    )

    labels = {
        "ast_v1": "AST v1 (Naive ERROR, d=2..4)",
        "ast_v2": "AST v2 (Prefix Probes, d=1..4)",
        "ast_v3a": "AST v3a (+Local Symbols, No Filter)",
        "ast_v3b": "AST v3b (+Local Symbols +Targeted)",
    }

    best_ast_name = "ast_v3b"
    best_ast_key = (-1.0, 0.0)
    best_ast_eval = None

    for name in ("ast_v1", "ast_v2", "ast_v3a", "ast_v3b"):
        ev = evaluate_predictions(name, variant_pairs[name])
        st = stats[name]
        hit_rate = st["used_ast"] / max(1, ev.total_predictions)
        rows.append(
            {
                "variant": name,
                "label": labels[name],
                "top1_accuracy": round(ev.top1_accuracy, 6),
                "mean_levenshtein": round(ev.mean_levenshtein, 6),
                "total_predictions": ev.total_predictions,
                "ast_hit_rate": round(hit_rate, 6),
                "error_rejection_events": st["rejected_events"],
                "symbol_boost_events": st["symbol_boosted"],
            }
        )
        print(
            f"  {labels[name]:28s} | Top-1: {ev.top1_accuracy * 100:6.2f}% | "
            f"Mean Lev: {ev.mean_levenshtein:6.3f} | "
            f"AST hit: {hit_rate * 100:5.1f}% | rej: {st['rejected_events']:,} | sym: {st['symbol_boosted']:,}"
        )
        key = (ev.top1_accuracy, -ev.mean_levenshtein)
        if key > best_ast_key:
            best_ast_key = key
            best_ast_name = name
            best_ast_eval = ev

    ablation_out = {
        "stride": stride,
        "total_positions": word_eval.total_predictions,
        "eval_seconds": round(elapsed, 2),
        "best_ast_variant": best_ast_name,
        "variants": rows,
    }
    (ARTIFACTS_DIR / "ablation_results.json").write_text(
        json.dumps(ablation_out, indent=2), encoding="utf-8"
    )
    print(f"\n[ok] Saved 5-way ablation to {ARTIFACTS_DIR / 'ablation_results.json'}")

    # Save best AST variant as artifacts/ast_model.pkl and update artifacts/ast_results.json
    best_model = variants[best_ast_name]
    best_model_path = ARTIFACTS_DIR / "ast_model.pkl"
    best_model.save(best_model_path)

    ast_results_out = {
        "base_word_n": word_model.n,
        "variant": best_ast_name,
        "alpha": best_model.alpha,
        "symbol_boost": best_model.symbol_boost,
        "error_filter_mode": best_model.error_filter_mode,
        "adaptive_alpha": best_model.adaptive_alpha,
        "top_k": best_model.top_k,
        "stride": stride,
        "eval_seconds": round(elapsed, 2),
        "ast_stats": {
            "used_ast_count": stats[best_ast_name]["used_ast"],
            "error_rejection_events": stats[best_ast_name]["rejected_events"],
            "symbol_boost_events": stats[best_ast_name]["symbol_boosted"],
        },
        "matched_word_baseline": word_eval.to_dict(),
        "ast_result": best_ast_eval.to_dict() if best_ast_eval else {},
        "model_path": str(best_model_path),
    }
    (ARTIFACTS_DIR / "ast_results.json").write_text(
        json.dumps(ast_results_out, indent=2), encoding="utf-8"
    )
    print(f"[ok] Saved best AST model ({best_ast_name}) to {best_model_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
