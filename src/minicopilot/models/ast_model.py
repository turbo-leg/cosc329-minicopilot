"""AST-guided code completion model using tree-sitter-python.

Architecture:
1. Extract AST ancestor path features at the cursor/truncation byte offset.
2. Rerank top-K candidates from the base WordNGramModel using learned P(token | ast_path)
   with hierarchical path backoff (depth 4 -> 3 -> 2), falling back to plain word n-gram
   when the AST path is unseen.
3. Re-parse `prefix + candidate` with tree-sitter-python and reject candidates that
   introduce new ERROR/MISSING syntax nodes.
"""

from __future__ import annotations

import math
import pickle
from collections import Counter, defaultdict
from pathlib import Path

import tree_sitter
import tree_sitter_python as tspython

from minicopilot.models.word_ngram import WordNGramModel
from minicopilot.tokenizer import NEWLINE_TOKEN, token_to_surface

MAX_PREFIX_BYTES = 4096
PATH_DEPTHS = (4, 3, 2, 1)
PREFIX_COMPLETION_PROBES = (b" _", b"_", b" _\n", b" )", b" ]", b" }", b" _:\n    pass\n")


def make_python_parser() -> tree_sitter.Parser:
    lang = tree_sitter.Language(tspython.language())
    return tree_sitter.Parser(lang)


def count_error_nodes(root: tree_sitter.Node) -> int:
    """Count ERROR and MISSING nodes in a tree-sitter AST, pruning clean subtrees in O(1)."""
    if not root.has_error:
        return 0
    count = 0
    stack = [root]
    while stack:
        node = stack.pop()
        if node.type == "ERROR" or node.is_missing:
            count += 1
        if node.has_error:
            stack.extend(node.children)
    return count


def slice_parse_window(prefix_bytes: bytes, max_bytes: int = MAX_PREFIX_BYTES) -> bytes:
    """Bound prefix length to avoid O(L^2) parsing on very large files while preserving structure."""
    if len(prefix_bytes) <= max_bytes:
        return prefix_bytes
    tail = prefix_bytes[-max_bytes:]
    # Prefer cutting at a top-level statement boundary (newline followed by non-whitespace)
    idx = 0
    while True:
        nl = tail.find(b"\n", idx)
        if nl == -1 or nl + 1 >= len(tail):
            break
        next_ch = tail[nl + 1 : nl + 2]
        if next_ch not in (b" ", b"\t", b"\n", b"\r", b"#"):
            return tail[nl + 1 :]
        idx = nl + 1
    first_nl = tail.find(b"\n")
    return tail[first_nl + 1 :] if first_nl != -1 else tail


def extract_ast_path_from_tree(
    tree: tree_sitter.Tree,
    byte_offset: int,
    max_depth: int = 4,
) -> tuple[str, ...]:
    """Extract upward AST ancestor node-type tuple ending at byte_offset - 1."""
    if byte_offset <= 0:
        return ("<BOS>",)
    target = max(0, byte_offset - 1)
    node = tree.root_node.descendant_for_byte_range(target, target)
    if node is None:
        return ("<NONE>",)

    path: list[str] = []
    cur: tree_sitter.Node | None = node
    while cur is not None and len(path) < max_depth:
        if cur.type != "ERROR":
            path.append(cur.type)
        cur = cur.parent
    return tuple(path) if path else ("ERROR",)


def _join_prefix_and_candidate(prefix_bytes: bytes, candidate_token: str) -> bytes:
    """Append candidate token surface text to prefix bytes with safe Python spacing."""
    surface = token_to_surface(candidate_token)
    if candidate_token == NEWLINE_TOKEN:
        return prefix_bytes + b"\n"
    if not prefix_bytes:
        return surface.encode("utf-8")
    last_byte = prefix_bytes[-1:]
    first_char = surface[0]
    # Insert a space if merging two identifier/alphanumeric characters would fuse tokens
    if (last_byte.isalnum() or last_byte == b"_") and (first_char.isalnum() or first_char == "_"):
        return prefix_bytes + b" " + surface.encode("utf-8")
    return prefix_bytes + surface.encode("utf-8")


class ASTCompletionModel:
    """AST path reranker + syntax ERROR-node filter on top of a WordNGramModel."""

    def __init__(
        self,
        word_model: WordNGramModel,
        path_counts: dict[int, dict[tuple[str, ...], dict[str, int]]],
        path_totals: dict[int, dict[tuple[str, ...], int]],
        alpha: float = 0.35,
        top_k: int = 10,
        reject_errors: bool = True,
    ) -> None:
        self.word_model = word_model
        self.path_counts = path_counts
        self.path_totals = path_totals
        self.alpha = alpha
        self.top_k = top_k
        self.reject_errors = reject_errors
        self._parser: tree_sitter.Parser | None = None

    @property
    def parser(self) -> tree_sitter.Parser:
        if self._parser is None:
            self._parser = make_python_parser()
        return self._parser

    def _lookup_path_dist(
        self, full_path: tuple[str, ...]
    ) -> tuple[dict[str, int] | None, int]:
        for depth in PATH_DEPTHS:
            if len(full_path) >= depth:
                key = full_path[:depth]
                dist = self.path_counts.get(depth, {}).get(key)
                if dist is not None:
                    return dist, self.path_totals[depth][key]
        return None, 0

    def predict_next_token(
        self,
        token_prefix: list[str],
        source_prefix_bytes: bytes,
    ) -> tuple[str, dict[str, object]]:
        """Predict next token using AST path reranking + ERROR-node rejection.

        Returns (predicted_token, metadata_dict).
        """
        candidates = self.word_model.top_k_predictions(token_prefix, k_candidates=self.top_k)
        if not candidates:
            return NEWLINE_TOKEN, {"used_ast": False, "rejected_count": 0}

        plain_top = candidates[0][0]
        if not source_prefix_bytes:
            return plain_top, {"used_ast": False, "rejected_count": 0}

        window = slice_parse_window(source_prefix_bytes)
        stripped = window.rstrip(b" \t")
        parse_target = stripped if stripped else window
        prefix_tree = self.parser.parse(parse_target)
        ast_path = extract_ast_path_from_tree(prefix_tree, len(parse_target))

        path_dist, path_total = self._lookup_path_dist(ast_path)
        used_ast = path_dist is not None

        if used_ast and path_dist is not None:
            vocab_v = self.word_model.vocab_size
            denom = path_total + vocab_v
            scored: list[tuple[float, str]] = []
            for tok, ngram_prob, _order in candidates:
                ast_cnt = path_dist.get(tok, 0)
                ast_prob = (ast_cnt + 1.0) / denom
                score = math.log(ngram_prob) + self.alpha * math.log(ast_prob)
                scored.append((score, tok))
            scored.sort(key=lambda x: x[0], reverse=True)
            ranked_tokens = [tok for _, tok in scored]
        else:
            # Fallback to plain word n-gram ranking
            ranked_tokens = [tok for tok, _, _ in candidates]

        if not self.reject_errors:
            return ranked_tokens[0], {
                "used_ast": used_ast,
                "ast_path": ast_path,
                "rejected_count": 0,
            }

        base_errors = count_error_nodes(prefix_tree.root_node)
        rejected = 0
        for tok in ranked_tokens:
            cand_bytes = _join_prefix_and_candidate(parse_target, tok)
            cand_tree = self.parser.parse(cand_bytes)
            cand_errors = count_error_nodes(cand_tree.root_node)
            if cand_errors <= base_errors:
                return tok, {
                    "used_ast": used_ast,
                    "ast_path": ast_path,
                    "rejected_count": rejected,
                }
            # Allow valid prefix-opening tokens (e.g., '=', '.', '(', 'def') whose only
            # parse error is an unfinished right-hand side at EOF.
            prefix_valid = False
            for probe in PREFIX_COMPLETION_PROBES:
                if count_error_nodes(self.parser.parse(cand_bytes + probe).root_node) <= base_errors:
                    prefix_valid = True
                    break
            if prefix_valid:
                return tok, {
                    "used_ast": used_ast,
                    "ast_path": ast_path,
                    "rejected_count": rejected,
                }
            rejected += 1

        # All candidates introduced new ERROR nodes -> fallback to plain word n-gram
        return plain_top, {
            "used_ast": used_ast,
            "ast_path": ast_path,
            "rejected_count": rejected,
            "fallback_all_rejected": True,
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            pickle.dump(
                {
                    "word_model": {
                        "n": self.word_model.n,
                        "vocab_size": self.word_model.vocab_size,
                        "top_k_table": self.word_model.top_k_table,
                        "context_totals": self.word_model.context_totals,
                    },
                    "path_counts": self.path_counts,
                    "path_totals": self.path_totals,
                    "alpha": self.alpha,
                    "top_k": self.top_k,
                    "reject_errors": self.reject_errors,
                },
                f,
                protocol=pickle.HIGHEST_PROTOCOL,
            )

    @classmethod
    def load(cls, path: Path) -> "ASTCompletionModel":
        with path.open("rb") as f:
            data = pickle.load(f)
        wm_data = data["word_model"]
        word_model = WordNGramModel(
            n=wm_data["n"],
            vocab_size=wm_data["vocab_size"],
            top_k_table=wm_data["top_k_table"],
            context_totals=wm_data["context_totals"],
        )
        return cls(
            word_model=word_model,
            path_counts=data["path_counts"],
            path_totals=data["path_totals"],
            alpha=data["alpha"],
            top_k=data["top_k"],
            reject_errors=data["reject_errors"],
        )


def train_ast_path_tables(
    train_records: list[dict],
    repos_dir: Path,
    min_path_count: int = 5,
    top_tokens_per_path: int = 50,
) -> tuple[
    dict[int, dict[tuple[str, ...], dict[str, int]]],
    dict[int, dict[tuple[str, ...], int]],
]:
    """Parse each training file once with tree-sitter-python and learn P(next_token | ast_path)."""
    parser = make_python_parser()
    raw_counts: dict[int, dict[tuple[str, ...], Counter[str]]] = {
        d: defaultdict(Counter) for d in PATH_DEPTHS
    }

    for rec in train_records:
        src_path = repos_dir / rec["rel_path"]
        if not src_path.exists():
            continue
        src_bytes = src_path.read_bytes()
        tree = parser.parse(src_bytes)
        tokens: list[str] = rec["tokens"]
        spans: list[list[int]] = rec["spans"]

        for i in range(1, len(tokens)):
            prev_end_byte = spans[i - 1][1]
            full_path = extract_ast_path_from_tree(tree, prev_end_byte, max_depth=max(PATH_DEPTHS))
            next_tok = tokens[i]
            for d in PATH_DEPTHS:
                if len(full_path) >= d:
                    raw_counts[d][full_path[:d]][next_tok] += 1

    path_counts: dict[int, dict[tuple[str, ...], dict[str, int]]] = {}
    path_totals: dict[int, dict[tuple[str, ...], int]] = {}
    for d in PATH_DEPTHS:
        d_counts: dict[tuple[str, ...], dict[str, int]] = {}
        d_totals: dict[tuple[str, ...], int] = {}
        for path_key, counter in raw_counts[d].items():
            total = sum(counter.values())
            if total < min_path_count:
                continue
            d_totals[path_key] = total
            d_counts[path_key] = dict(counter.most_common(top_tokens_per_path))
        path_counts[d] = d_counts
        path_totals[d] = d_totals

    return path_counts, path_totals
