"""Unit and integration tests for COSC 329 Mini-Copilot."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from minicopilot.metrics import evaluate_predictions, levenshtein_distance
from minicopilot.models.ast_model import (
    ASTCompletionModel,
    count_error_nodes,
    extract_ast_path_from_tree,
    extract_local_symbols,
    make_python_parser,
)
from minicopilot.models.letter_ngram import build_letter_model, train_letter_ngram_tables
from minicopilot.models.word_ngram import build_word_model, train_word_ngram_tables
from minicopilot.server import app, compute_jes_score, format_insertion
from minicopilot.tokenizer import NEWLINE_TOKEN, NUM_TOKEN, STR_TOKEN, tokenize_source


def _ref_levenshtein(a: str, b: str) -> int:
    dp = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev = dp[0]
        dp[0] = i
        for j, cb in enumerate(b, 1):
            cur = dp[j]
            cost = 0 if ca == cb else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return dp[-1]


def test_tokenizer_rules():
    code = '''"""Module docstring should be dropped."""
# Comment should be dropped
def add(x, y):
    """Function docstring should be dropped."""
    label = "hello world"
    msg = f"sum={x + y}"
    return x + y + 42
'''
    tokens = tokenize_source(code)
    assert "Module docstring" not in " ".join(tokens)
    assert "Function docstring" not in " ".join(tokens)
    assert "#" not in tokens
    assert tokens.count(STR_TOKEN) == 2
    assert tokens.count(NUM_TOKEN) == 1
    assert NEWLINE_TOKEN in tokens
    assert tokens[:6] == ["def", "add", "(", "x", ",", "y"]


def test_tokenizer_partial_prefix_strips_synthetic_newline():
    """Regression test for Bug #8: allow_partial=True must strip synthetic EOF NEWLINE."""
    assert tokenize_source("for i in ", allow_partial=True)[-1] == "in"
    assert tokenize_source("self.", allow_partial=True)[-1] == "."
    assert tokenize_source("import ", allow_partial=True)[-1] == "import"
    # Real trailing newline MUST be preserved
    assert tokenize_source("x = 1\n", allow_partial=True)[-1] == NEWLINE_TOKEN


def test_metrics_exact():
    for a, b in [("return", "return"), ("self", "cls"), ("<STR>", "<NUM>"), ("", "abc")]:
        assert levenshtein_distance(a, b) == _ref_levenshtein(a, b)

    res = evaluate_predictions("dummy", [("def", "def"), ("x", "y"), ("foo", "for")])
    assert res.total_predictions == 3
    assert abs(res.top1_accuracy - (1 / 3)) < 1e-9
    assert abs(res.mean_levenshtein - (2 / 3)) < 1e-9


def test_split_has_zero_file_overlap_and_ratio():
    manifest_path = PROJECT_ROOT / "data" / "split_manifest.json"
    if not manifest_path.exists():
        return
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["overlap_count"] == 0
    total = manifest["train_files"] + manifest["test_files"]
    train_ratio = manifest["train_files"] / total
    assert 0.68 <= train_ratio <= 0.72


def test_letter_model_nonempty_and_loop_guard():
    seqs = [
        ["def", "foo", "(", "self", ")", ":", NEWLINE_TOKEN, "return", "self", ".", "x"],
        ["def", "bar", "(", "self", ")", ":", NEWLINE_TOKEN, "return", "self", ".", "x"],
    ]
    best_next, best_ns = train_letter_ngram_tables(seqs, max_n=6, min_count=1)
    # n=1 unigram must never return empty string
    lm1 = build_letter_model(1, best_next, best_ns)
    pred1 = lm1.predict_next_token(["return"])
    assert len(pred1) >= 1 and len(pred1) <= 40

    # n=6 predicts exact token and respects max_len loop guard
    lm6 = build_letter_model(6, best_next, best_ns)
    assert lm6.predict_next_token(["return", "self", "."]) == "x"


def test_word_model_laplace_and_backoff():
    seqs = [
        ["def", "foo", "(", "self", ")", ":", NEWLINE_TOKEN, "return", "self", ".", "x"],
        ["def", "bar", "(", "self", ")", ":", NEWLINE_TOKEN, "return", "self", ".", "x"],
        ["def", "baz", "(", "self", ")", ":", NEWLINE_TOKEN, "return", "self", ".", "y"],
    ]
    vocab_size, top_k, totals = train_word_ngram_tables(
        seqs, max_n=4, top_k=5, min_count_high_order=1
    )
    wm = build_word_model(4, vocab_size, top_k, totals)

    # Exact Laplace add-1 probability: count("x" | "return", "self", ".") == 2, total == 3
    cands = wm.top_k_predictions(["return", "self", "."], k_candidates=5)
    top_tok, top_prob, order = cands[0]
    assert top_tok == "x"
    assert order == 4
    expected_prob = (2 + 1.0) / (3 + vocab_size)
    assert abs(top_prob - expected_prob) < 1e-12

    # Backoff on unseen long prefix falls back to ("self", ".") -> order 3
    bo_cands = wm.top_k_predictions(["unseen_a", "unseen_b", "self", "."], k_candidates=5)
    assert bo_cands[0][0] == "x"
    assert bo_cands[0][2] == 3


def test_ast_local_symbol_extraction():
    parser = make_python_parser()
    src = b"""import httpx as hx
from fastapi import FastAPI

class Worker:
    def run(self, client, timeout: int = 5):
        self.endpoint = "https://example.com"
        payload = client.get(self.endpoint)
        for item in payload:
            pass
"""
    tree = parser.parse(src)
    syms = extract_local_symbols(tree)
    for expected in ("hx", "FastAPI", "Worker", "run", "client", "timeout", "endpoint", "payload", "item"):
        assert expected in syms
    assert "self" not in syms


def test_ast_error_rejection_and_prefix_probes():
    parser = make_python_parser()
    prefix = b"def f(x):\n    return "
    tree = parser.parse(prefix.rstrip(b" "))
    path = extract_ast_path_from_tree(tree, len(prefix.rstrip(b" ")))
    assert len(path) >= 2
    assert count_error_nodes(parser.parse(b"def f(x):\n    return x\n").root_node) == 0
    assert count_error_nodes(parser.parse(b"def f(x):\n    return )\n").root_node) > 0


def test_ast_v3_symbol_boost_reranking():
    """Verify AST v3 boosts a locally defined identifier over a globally slightly higher-count one."""
    seqs = [
        ["return", "global_var"],
        ["return", "global_var"],
        ["return", "global_var"],
        ["return", "local_resp"],
        ["return", "local_resp"],
    ]
    vocab_size, top_k, totals = train_word_ngram_tables(seqs, max_n=2, top_k=5, min_count_high_order=1)
    wm = build_word_model(2, vocab_size, top_k, totals)
    assert wm.predict_next_token(["return"]) == "global_var"

    ast_m = ASTCompletionModel(
        word_model=wm,
        path_counts={1: {}, 2: {}, 3: {}, 4: {}},
        path_totals={1: {}, 2: {}, 3: {}, 4: {}},
        alpha=0.0,
        top_k=5,
        reject_errors=False,
        symbol_boost=1.0,
        error_filter_mode="none",
    )
    src = b"def fetch():\n    local_resp = 1\n    return "
    pred, meta = ast_m.predict_next_token(["return"], src)
    assert pred == "local_resp"
    assert meta["symbol_boosted"] is True


def test_format_insertion_spacing():
    assert format_insertion("return", "self") == " self"
    assert format_insertion("return ", "self") == "self"
    assert format_insertion("foo(a,", "b") == " b"
    assert format_insertion("x = 1", NEWLINE_TOKEN) == "\n"


def test_jes_score_formula():
    # p=0.8, len("response")=8 -> 0.8*8 - 0.2*1.0 = 6.2
    assert compute_jes_score(0.8, "response") == 6.2
    # p=0.1, len(")")=1 -> 0.1*1 - 0.9*1.0 = -0.8
    assert compute_jes_score(0.1, ")") == -0.8


def test_fastapi_home_and_info_endpoints():
    artifacts = PROJECT_ROOT / "artifacts"
    if not (artifacts / "best_letter_model.pkl").exists():
        return
    client = TestClient(app)
    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "Mini-Copilot" in r_home.text
    assert "Prediction Inspector" in r_home.text

    r_info = client.get("/api/info")
    assert r_info.status_code == 200
    info = r_info.json()
    assert info["letter_n"] == 10
    assert info["summary"]["winner_type"] in ("ast", "word")


def test_fastapi_complete_winner_inspector_schema():
    artifacts = PROJECT_ROOT / "artifacts"
    if not (artifacts / "ast_model.pkl").exists():
        return
    client = TestClient(app)
    code = "def fetch_items(client, url):\n    response = client.get(url)\n    return "
    r = client.post("/api/complete", json={"code": code, "cursor": len(code), "model": "winner"})
    assert r.status_code == 200
    body = r.json()
    assert body["raw_token"]
    assert 1 <= len(body["top_candidates"]) <= 5
    assert body["backoff_order"] >= 1
    assert len(body["ast_path"]) >= 1
    assert "response" in body["local_symbols"]
    assert isinstance(body["jes_score"], float)


def test_fastapi_complete_letter_mode():
    artifacts = PROJECT_ROOT / "artifacts"
    if not (artifacts / "best_letter_model.pkl").exists():
        return
    client = TestClient(app)
    r = client.post(
        "/api/complete",
        json={"code": "def foo(self):\n    return ", "cursor": 26, "model": "letter"},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["model_used"] == "letter_n10"
    assert body["raw_token"]
    assert len(body["top_candidates"]) == 1
