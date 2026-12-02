"""Word (token-level) n-gram models for n=1..10 with Laplace add-1 smoothing and backoff."""

from __future__ import annotations

import math
import pickle
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable


class WordNGramModel:
    """Word n-gram model of order n with Laplace add-1 smoothing and Katz-style backoff."""

    def __init__(
        self,
        n: int,
        vocab_size: int,
        top_k_table: dict[int, dict[tuple[str, ...], list[tuple[str, int]]]],
        context_totals: dict[int, dict[tuple[str, ...], int]],
    ) -> None:
        self.n = n
        self.vocab_size = vocab_size
        self.top_k_table = top_k_table
        self.context_totals = context_totals

    def _backoff_order_and_ctx(self, prefix: list[str]) -> tuple[int, tuple[str, ...]]:
        """Find the longest observed context suffix from order n down to 1."""
        max_k = min(self.n, len(prefix) + 1)
        for k in range(max_k, 1, -1):
            ctx = tuple(prefix[-(k - 1) :])
            if ctx in self.top_k_table[k]:
                return k, ctx
        return 1, ()

    def top_k_predictions(
        self,
        prefix: list[str],
        k_candidates: int = 10,
    ) -> list[tuple[str, float, int]]:
        """Return top-k (token, laplace_add1_prob, matched_order) using backoff."""
        order, ctx = self._backoff_order_and_ctx(prefix)
        total = self.context_totals[order][ctx]
        denom = total + self.vocab_size
        entries = self.top_k_table[order][ctx][:k_candidates]
        return [(tok, (cnt + 1.0) / denom, order) for tok, cnt in entries]

    def log_prob_laplace(self, token: str, prefix: list[str]) -> float:
        """Compute exact Laplace add-1 log-probability of token under the backed-off context."""
        order, ctx = self._backoff_order_and_ctx(prefix)
        total = self.context_totals[order][ctx]
        denom = total + self.vocab_size
        count = 0
        for tok, cnt in self.top_k_table[order][ctx]:
            if tok == token:
                count = cnt
                break
        return math.log((count + 1.0) / denom)

    def predict_next_token(self, prefix: list[str]) -> str:
        """Return the Top-1 next token prediction."""
        order, ctx = self._backoff_order_and_ctx(prefix)
        return self.top_k_table[order][ctx][0][0]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            pickle.dump(
                {
                    "n": self.n,
                    "vocab_size": self.vocab_size,
                    "top_k_table": self.top_k_table,
                    "context_totals": self.context_totals,
                },
                f,
                protocol=pickle.HIGHEST_PROTOCOL,
            )

    @classmethod
    def load(cls, path: Path) -> "WordNGramModel":
        with path.open("rb") as f:
            data = pickle.load(f)
        return cls(
            n=data["n"],
            vocab_size=data["vocab_size"],
            top_k_table=data["top_k_table"],
            context_totals=data["context_totals"],
        )


def train_word_ngram_tables(
    token_sequences: list[list[str]],
    max_n: int = 10,
    top_k: int = 10,
    min_count_high_order: int = 2,
) -> tuple[
    int,
    dict[int, dict[tuple[str, ...], list[tuple[str, int]]]],
    dict[int, dict[tuple[str, ...], int]],
]:
    """Train Laplace add-1 word n-gram tables for orders k=1..max_n."""
    vocab: set[str] = set()
    for seq in token_sequences:
        vocab.update(seq)
    vocab_size = len(vocab) + 1  # +1 for <UNK>

    top_k_table: dict[int, dict[tuple[str, ...], list[tuple[str, int]]]] = {}
    context_totals: dict[int, dict[tuple[str, ...], int]] = {}

    for k in range(1, max_n + 1):
        counts: dict[tuple[str, ...], Counter[str]] = defaultdict(Counter)
        ctx_len = k - 1
        for seq in token_sequences:
            seq_len = len(seq)
            if seq_len < k:
                continue
            if ctx_len == 0:
                counts[()].update(seq)
            else:
                for i in range(ctx_len, seq_len):
                    ctx = tuple(seq[i - ctx_len : i])
                    counts[ctx][seq[i]] += 1

        k_top: dict[tuple[str, ...], list[tuple[str, int]]] = {}
        k_totals: dict[tuple[str, ...], int] = {}
        threshold = min_count_high_order if k >= 5 else 1

        for ctx, counter in counts.items():
            total = sum(counter.values())
            if total < threshold:
                continue
            k_totals[ctx] = total
            k_top[ctx] = counter.most_common(top_k)

        top_k_table[k] = k_top
        context_totals[k] = k_totals
        del counts

    return vocab_size, top_k_table, context_totals


def build_word_model(
    n: int,
    vocab_size: int,
    all_top_k: dict[int, dict[tuple[str, ...], list[tuple[str, int]]]],
    all_totals: dict[int, dict[tuple[str, ...], int]],
) -> WordNGramModel:
    """Slice a standalone WordNGramModel of order n from precomputed tables."""
    return WordNGramModel(
        n=n,
        vocab_size=vocab_size,
        top_k_table={k: all_top_k[k] for k in range(1, n + 1)},
        context_totals={k: all_totals[k] for k in range(1, n + 1)},
    )
