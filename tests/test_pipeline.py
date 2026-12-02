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
    make_python_parser,
)
from minicopilot.models.letter_ngram import build_letter_model, train_letter_ngram_tables
from minicopilot.models.word_ngram import build_word_model, train_word_ngram_tables
from minicopilot.server import app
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


def test_metrics_exact():
    for a, b in [("return", "return"), ("self", "cls"), ("<STR>", "<NUM>"), ("", "abc")]:
        assert levenshtein_distance(a, b) == _ref_levenshtein(a, b)

    res = evaluate_predictions("dummy", [("def", "def"), ("x", "y"), ("foo", "for")])
    assert res.total_predictions == 3
    assert abs(res.top1_accuracy - (1 / 3)) < 1e-9
    assert abs(res.mean_levenshtein - (2 / 3)) < 1e-9


def test_split_has_zero_file_overlap():
    manifest_path = PROJECT_ROOT / "data" / "split_manifest.json"
    if not manifest_path.exists():
        return
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["overlap_count"] == 0
    assert manifest["train_files"] > 0
    assert manifest["test_files"] > 0


def test_letter_and_word_models_toy():
    seqs = [
        ["def", "foo", "(", "self", ")", ":", NEWLINE_TOKEN, "return", "self", ".", "x"],
        ["def", "bar", "(", "self", ")", ":", NEWLINE_TOKEN, "return", "self", ".", "x"],
    ]
    best_next, best_ns = train_letter_ngram_tables(seqs, max_n=6, min_count=1)
    lm = build_letter_model(6, best_next, best_ns)
    assert lm.predict_next_token(["return", "self", "."]) == "x"

    vocab_size, top_k, totals = train_word_ngram_tables(seqs, max_n=4, top_k=5, min_count_high_order=1)
    wm = build_word_model(4, vocab_size, top_k, totals)
    assert wm.predict_next_token(["return", "self", "."]) == "x"
    # Backoff on unseen long prefix
    assert wm.predict_next_token(["unseen_a", "unseen_b", "self", "."]) == "x"


def test_ast_error_rejection_and_path():
    parser = make_python_parser()
    prefix = b"def f(x):\n    return "
    tree = parser.parse(prefix.rstrip(b" "))
    path = extract_ast_path_from_tree(tree, len(prefix.rstrip(b" ")))
    assert len(path) >= 2
    assert count_error_nodes(parser.parse(b"def f(x):\n    return x\n").root_node) == 0
    assert count_error_nodes(parser.parse(b"def f(x):\n    return )\n").root_node) > 0


def test_fastapi_endpoints():
    artifacts = PROJECT_ROOT / "artifacts"
    if not (artifacts / "best_letter_model.pkl").exists():
        return
    client = TestClient(app)
    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "Mini-Copilot" in r_home.text

    r_info = client.get("/api/info")
    assert r_info.status_code == 200

    for mode in ("winner", "letter"):
        r_comp = client.post(
            "/api/complete",
            json={"code": "def foo(self):\n    return ", "cursor": 26, "model": mode},
        )
        assert r_comp.status_code == 200
        body = r_comp.json()
        assert body["raw_token"]
        assert body["model_used"]
