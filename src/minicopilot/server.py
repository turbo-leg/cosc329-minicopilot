"""FastAPI backend for the COSC 329 Mini-Copilot web editor."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from minicopilot.models.ast_model import (
    ASTCompletionModel,
    extract_ast_path_from_tree,
    extract_local_symbols,
    is_plain_identifier,
    make_python_parser,
    slice_parse_window,
)
from minicopilot.models.letter_ngram import LetterNGramModel
from minicopilot.models.word_ngram import WordNGramModel
from minicopilot.tokenizer import NEWLINE_TOKEN, token_to_surface, tokenize_source

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
WEB_DIR = PROJECT_ROOT / "web"


class CompleteRequest(BaseModel):
    code: str
    cursor: int | None = None
    model: Literal["winner", "letter"] = "winner"


class CandidateInfo(BaseModel):
    token: str
    surface: str
    prob: float
    order: int
    local_symbol: bool = False


class CompleteResponse(BaseModel):
    raw_token: str
    suggestion: str
    model_used: str
    latency_ms: float
    meta: dict[str, object]
    top_candidates: list[CandidateInfo] = []
    backoff_order: int = 0
    ast_path: list[str] = []
    local_symbols: list[str] = []
    jes_score: float = 0.0


def format_insertion(prefix: str, raw_token: str) -> str:
    """Turn a predicted normalized token into clean inline insertion text at the cursor."""
    surface = token_to_surface(raw_token)
    if raw_token == NEWLINE_TOKEN:
        return "\n"
    if not prefix:
        return surface
    last_ch = prefix[-1]
    first_ch = surface[0]
    # Add a leading space when two identifier/alphanumeric tokens would otherwise fuse
    if (last_ch.isalnum() or last_ch == "_") and (first_ch.isalnum() or first_ch == "_"):
        return " " + surface
    # Add a space after commas/colons/keywords when helpful
    if last_ch == "," and first_ch not in (")", "]", "}", "\n"):
        return " " + surface
    return surface


def compute_jes_score(top_prob: float, suggestion: str, dismiss_cost: float = 1.0) -> float:
    """Estimate Joint Expected Savings (keystrokes saved minus expected dismissal/correction cost)."""
    gain = max(1, len(suggestion))
    return round(top_prob * gain - (1.0 - top_prob) * dismiss_cost, 3)


class ModelRegistry:
    """Lazy-loaded container for the winning model and best letter model."""

    def __init__(self, artifacts_dir: Path = ARTIFACTS_DIR) -> None:
        self.artifacts_dir = artifacts_dir
        self.letter_model: LetterNGramModel | None = None
        self.word_model: WordNGramModel | None = None
        self.ast_model: ASTCompletionModel | None = None
        self.winner_type: Literal["ast", "word"] = "ast"
        self.summary: dict[str, object] = {}
        self._parser = make_python_parser()
        self._loaded = False

    def load(self) -> None:
        if self._loaded:
            return
        letter_path = self.artifacts_dir / "best_letter_model.pkl"
        word_path = self.artifacts_dir / "best_word_model.pkl"
        ast_path = self.artifacts_dir / "ast_model.pkl"
        summary_path = self.artifacts_dir / "summary.json"

        if summary_path.exists():
            self.summary = json.loads(summary_path.read_text(encoding="utf-8"))
            self.winner_type = self.summary.get("winner_type", "ast")

        if letter_path.exists():
            self.letter_model = LetterNGramModel.load(letter_path)
        if ast_path.exists():
            self.ast_model = ASTCompletionModel.load(ast_path)
            self.word_model = self.ast_model.word_model
        elif word_path.exists():
            self.word_model = WordNGramModel.load(word_path)

        if self.winner_type == "ast" and self.ast_model is None and self.word_model is not None:
            self.winner_type = "word"
        self._loaded = True

    def _inspect_prefix_ast(self, prefix: str) -> tuple[list[str], set[str]]:
        if not prefix:
            return ["<BOS>"], set()
        window = slice_parse_window(prefix.encode("utf-8"))
        stripped = window.rstrip(b" \t")
        parse_target = stripped if stripped else window
        tree = self._parser.parse(parse_target)
        path = list(extract_ast_path_from_tree(tree, len(parse_target)))
        symbols = extract_local_symbols(tree)
        return path, symbols

    def predict_with_inspector(
        self,
        prefix: str,
        mode: Literal["winner", "letter"],
    ) -> dict[str, object]:
        self.load()
        tokens = tokenize_source(prefix, allow_partial=True)
        ast_path, local_symbols = self._inspect_prefix_ast(prefix)
        sorted_symbols = sorted(local_symbols)[:15]

        if mode == "letter":
            if self.letter_model is None:
                raise HTTPException(status_code=503, detail="Best letter model not loaded.")
            pred = self.letter_model.predict_next_token(tokens)
            surface = token_to_surface(pred)
            top_candidates = [
                CandidateInfo(
                    token=pred,
                    surface=surface,
                    prob=1.0,
                    order=self.letter_model.n,
                    local_symbol=pred in local_symbols and is_plain_identifier(pred),
                )
            ]
            return {
                "raw_token": pred,
                "model_used": f"letter_n{self.letter_model.n}",
                "meta": {"n": self.letter_model.n},
                "top_candidates": top_candidates,
                "backoff_order": self.letter_model.n,
                "ast_path": ast_path,
                "local_symbols": sorted_symbols,
                "top_prob": 0.5,
            }

        # Winner mode (AST v3 + Word n=10, or Word n=10 fallback)
        if self.winner_type == "ast" and self.ast_model is not None:
            pred, meta = self.ast_model.predict_next_token(tokens, prefix.encode("utf-8"))
            label = f"ast_v3_on_word_n{self.ast_model.word_model.n}"
            raw_cands = self.ast_model.word_model.top_k_predictions(tokens, k_candidates=10)
            path_dist, path_total = self.ast_model._lookup_path_dist(tuple(ast_path))
            vocab_v = self.ast_model.word_model.vocab_size
            denom = path_total + vocab_v if path_dist is not None else 1

            scored_items: list[tuple[float, str, int]] = []
            for tok, ngram_prob, order in raw_cands:
                score = math.log(ngram_prob)
                if path_dist is not None and self.ast_model.alpha > 0.0:
                    ast_prob = (path_dist.get(tok, 0) + 1.0) / denom
                    eff_alpha = (
                        self.ast_model.alpha / max(1.0, float(order - 1))
                        if self.ast_model.adaptive_alpha
                        else self.ast_model.alpha
                    )
                    score += eff_alpha * math.log(ast_prob)
                if (
                    self.ast_model.symbol_boost > 0.0
                    and tok in local_symbols
                    and is_plain_identifier(tok)
                ):
                    score += self.ast_model.symbol_boost
                scored_items.append((score, tok, order))

            scored_items.sort(key=lambda x: x[0], reverse=True)
            top5 = scored_items[:5]
            if top5:
                max_s = top5[0][0]
                exps = [math.exp(s - max_s) for s, _, _ in top5]
                total_e = sum(exps) or 1.0
                top_candidates = [
                    CandidateInfo(
                        token=tok,
                        surface=token_to_surface(tok),
                        prob=round(e / total_e, 4),
                        order=order,
                        local_symbol=tok in local_symbols and is_plain_identifier(tok),
                    )
                    for (_, tok, order), e in zip(top5, exps)
                ]
                backoff_order = top5[0][2]
                top_prob = top_candidates[0].prob
            else:
                top_candidates = []
                backoff_order = 1
                top_prob = 0.0

            return {
                "raw_token": pred,
                "model_used": label,
                "meta": meta,
                "top_candidates": top_candidates,
                "backoff_order": backoff_order,
                "ast_path": ast_path,
                "local_symbols": sorted_symbols,
                "top_prob": top_prob,
            }

        if self.word_model is not None:
            raw_cands = self.word_model.top_k_predictions(tokens, k_candidates=5)
            pred = raw_cands[0][0] if raw_cands else NEWLINE_TOKEN
            prob_sum = sum(p for _, p, _ in raw_cands) or 1.0
            top_candidates = [
                CandidateInfo(
                    token=tok,
                    surface=token_to_surface(tok),
                    prob=round(p / prob_sum, 4),
                    order=order,
                    local_symbol=tok in local_symbols and is_plain_identifier(tok),
                )
                for tok, p, order in raw_cands
            ]
            backoff_order = raw_cands[0][2] if raw_cands else 1
            top_prob = raw_cands[0][1] if raw_cands else 0.0
            return {
                "raw_token": pred,
                "model_used": f"word_n{self.word_model.n}",
                "meta": {"n": self.word_model.n},
                "top_candidates": top_candidates,
                "backoff_order": backoff_order,
                "ast_path": ast_path,
                "local_symbols": sorted_symbols,
                "top_prob": top_prob,
            }

        raise HTTPException(status_code=503, detail="Winning model not loaded.")


registry = ModelRegistry()
app = FastAPI(title="COSC 329 Mini-Copilot")


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    html_path = WEB_DIR / "index.html"
    if not html_path.exists():
        raise HTTPException(status_code=404, detail="web/index.html not found")
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@app.get("/api/info")
def info() -> dict[str, object]:
    registry.load()
    return {
        "winner_type": registry.winner_type,
        "letter_n": registry.letter_model.n if registry.letter_model else None,
        "word_n": registry.word_model.n if registry.word_model else None,
        "ast_loaded": registry.ast_model is not None,
        "summary": registry.summary,
    }


@app.post("/api/complete", response_model=CompleteResponse)
def complete(req: CompleteRequest) -> CompleteResponse:
    t0 = time.perf_counter()
    cursor = len(req.code) if req.cursor is None else max(0, min(req.cursor, len(req.code)))
    prefix = req.code[:cursor]

    res = registry.predict_with_inspector(prefix, req.model)
    raw_token = str(res["raw_token"])
    model_used = str(res["model_used"])
    meta = dict(res["meta"])  # type: ignore[arg-type]
    suggestion = format_insertion(prefix, raw_token)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    jes_score = compute_jes_score(float(res["top_prob"]), suggestion)

    clean_meta = {
        k: list(v) if isinstance(v, tuple) else v
        for k, v in meta.items()
    }
    return CompleteResponse(
        raw_token=raw_token,
        suggestion=suggestion,
        model_used=model_used,
        latency_ms=latency_ms,
        meta=clean_meta,
        top_candidates=res["top_candidates"],  # type: ignore[arg-type]
        backoff_order=int(res["backoff_order"]),
        ast_path=list(res["ast_path"]),  # type: ignore[arg-type]
        local_symbols=list(res["local_symbols"]),  # type: ignore[arg-type]
        jes_score=jes_score,
    )
