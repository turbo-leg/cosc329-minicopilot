"""Letter (character-level) n-gram models for n=1..10.

Trained on space-delimited normalized token streams. To predict the next token
at a truncated position, autoregressively generates characters using backoff
from order n down to 1 until a space delimiter is emitted (or max_len is reached).
"""

from __future__ import annotations

import pickle
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

from minicopilot.tokenizer import join_tokens_for_chars

TOKEN_DELIM = " "


class LetterNGramModel:
    """Compiled letter n-gram model of order n (supports backoff 1..n)."""

    def __init__(
        self,
        n: int,
        best_next: dict[int, dict[str, str]],
        best_nonspace: dict[int, dict[str, str]],
    ) -> None:
        self.n = n
        self.best_next = best_next
        self.best_nonspace = best_nonspace

    def _next_char(self, buf: str, allow_space: bool) -> str:
        table_map = self.best_next if allow_space else self.best_nonspace
        max_k = min(self.n, len(buf) + 1)
        for k in range(max_k, 0, -1):
            ctx = buf[-(k - 1) :] if k > 1 else ""
            ch = table_map[k].get(ctx)
            if ch is not None:
                return ch
        return "e"

    def predict_next_token_from_chars(self, char_prefix: str, max_len: int = 40) -> str:
        """Autoregressively predict the next token given the preceding character stream."""
        buf = char_prefix
        out: list[str] = []
        for step in range(max_len):
            ch = self._next_char(buf, allow_space=(step > 0))
            if ch == TOKEN_DELIM:
                break
            out.append(ch)
            buf = (buf + ch)[-(self.n - 1) :] if self.n > 1 else ""
        return "".join(out)

    def predict_next_token(self, token_prefix: list[str], max_len: int = 40) -> str:
        """Predict the next token given a list of preceding normalized tokens."""
        if not token_prefix:
            char_prefix = ""
        else:
            # Only need the trailing (n - 1) characters including the delimiter space
            tail = join_tokens_for_chars(token_prefix[-self.n :]) + TOKEN_DELIM
            char_prefix = tail[-(self.n - 1) :] if self.n > 1 else ""
        return self.predict_next_token_from_chars(char_prefix, max_len=max_len)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            pickle.dump(
                {
                    "n": self.n,
                    "best_next": self.best_next,
                    "best_nonspace": self.best_nonspace,
                },
                f,
                protocol=pickle.HIGHEST_PROTOCOL,
            )

    @classmethod
    def load(cls, path: Path) -> "LetterNGramModel":
        with path.open("rb") as f:
            data = pickle.load(f)
        return cls(
            n=data["n"],
            best_next=data["best_next"],
            best_nonspace=data["best_nonspace"],
        )


def train_letter_ngram_tables(
    token_sequences: Iterable[list[str]],
    max_n: int = 10,
    min_count: int = 2,
) -> tuple[dict[int, dict[str, str]], dict[int, dict[str, str]]]:
    """Train compiled argmax tables for orders k=1..max_n, one order at a time to keep RAM low.

    min_count prunes singleton contexts for higher orders (k >= 5) to bound memory while
    preserving backoff to lower orders.
    """
    streams = [join_tokens_for_chars(seq) + TOKEN_DELIM for seq in token_sequences if seq]
    best_next: dict[int, dict[str, str]] = {}
    best_nonspace: dict[int, dict[str, str]] = {}

    for k in range(1, max_n + 1):
        counts: dict[str, Counter[str]] = defaultdict(Counter)
        ctx_len = k - 1
        for s in streams:
            if len(s) < k:
                continue
            if ctx_len == 0:
                counts[""].update(s)
            else:
                for i in range(ctx_len, len(s)):
                    counts[s[i - ctx_len : i]][s[i]] += 1

        k_best: dict[str, str] = {}
        k_nonspace: dict[str, str] = {}
        threshold = min_count if k >= 5 else 1

        for ctx, counter in counts.items():
            total = sum(counter.values())
            if total < threshold:
                continue
            top_ch, _ = counter.most_common(1)[0]
            k_best[ctx] = top_ch
            if top_ch != TOKEN_DELIM:
                k_nonspace[ctx] = top_ch
            else:
                for ch, _ in counter.most_common():
                    if ch != TOKEN_DELIM:
                        k_nonspace[ctx] = ch
                        break

        best_next[k] = k_best
        best_nonspace[k] = k_nonspace
        del counts

    return best_next, best_nonspace


def build_letter_model(
    n: int,
    all_best_next: dict[int, dict[str, str]],
    all_best_nonspace: dict[int, dict[str, str]],
) -> LetterNGramModel:
    """Slice a standalone LetterNGramModel of order n from precomputed tables."""
    return LetterNGramModel(
        n=n,
        best_next={k: all_best_next[k] for k in range(1, n + 1)},
        best_nonspace={k: all_best_nonspace[k] for k in range(1, n + 1)},
    )
