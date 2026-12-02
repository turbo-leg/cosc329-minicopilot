"""FastAPI backend for the COSC 329 Mini-Copilot web editor."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from minicopilot.models.ast_model import ASTCompletionModel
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


class CompleteResponse(BaseModel):
    raw_token: str
    suggestion: str
    model_used: str
    latency_ms: float
    meta: dict[str, object]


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


class ModelRegistry:
    """Lazy-loaded container for the winning model and best letter model."""

    def __init__(self, artifacts_dir: Path = ARTIFACTS_DIR) -> None:
        self.artifacts_dir = artifacts_dir
        self.letter_model: LetterNGramModel | None = None
        self.word_model: WordNGramModel | None = None
        self.ast_model: ASTCompletionModel | None = None
        self.winner_type: Literal["ast", "word"] = "ast"
        self.summary: dict[str, object] = {}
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
        if word_path.exists():
            self.word_model = WordNGramModel.load(word_path)

        if self.winner_type == "ast" and self.ast_model is None and self.word_model is not None:
            self.winner_type = "word"
        self._loaded = True

    def predict(
        self,
        prefix: str,
        mode: Literal["winner", "letter"],
    ) -> tuple[str, str, dict[str, object]]:
        self.load()
        tokens = tokenize_source(prefix, allow_partial=True)

        if mode == "letter":
            if self.letter_model is None:
                raise HTTPException(status_code=503, detail="Best letter model not loaded.")
            pred = self.letter_model.predict_next_token(tokens)
            return pred, f"letter_n{self.letter_model.n}", {"n": self.letter_model.n}

        # Winner mode
        if self.winner_type == "ast" and self.ast_model is not None:
            pred, meta = self.ast_model.predict_next_token(tokens, prefix.encode("utf-8"))
            label = f"ast_on_word_n{self.ast_model.word_model.n}"
            return pred, label, meta

        if self.word_model is not None:
            pred = self.word_model.predict_next_token(tokens)
            return pred, f"word_n{self.word_model.n}", {"n": self.word_model.n}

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

    raw_token, model_used, meta = registry.predict(prefix, req.model)
    suggestion = format_insertion(prefix, raw_token)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    # Ensure meta values are JSON-serializable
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
    )
