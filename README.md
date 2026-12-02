# COSC 329 Mini-Copilot

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Tree-sitter](https://img.shields.io/badge/Tree--sitter-Python%20AST-2E7D32)](https://tree-sitter.github.io/tree-sitter/)
[![pytest](https://img.shields.io/badge/pytest-6%2F6%20passing-brightgreen?logo=pytest&logoColor=white)](tests/test_pipeline.py)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Railway-1D4ED8?logo=railway&logoColor=white)](https://web-production-cf954d67.up.railway.app)

> **Live Demo:** Try the interactive Tab-to-accept web editor directly in your browser at **[https://web-production-cf954d67.up.railway.app](https://web-production-cf954d67.up.railway.app)** — toggle live between the empirical winner (**Word `n=10`**) and **Best Letter (`n=10`)**.

A solo Python code-completion engine built for **COSC 329** that predicts the next token at every truncated cursor position across 10 open-source Python repositories (`requests`, `flask`, `fastapi`, `click`, `rich`, `httpx`, `pydantic`, `jinja2`, `attrs`, `tqdm`). It systematically benchmarks character-level **Letter n-grams** (`n=1..10`), **Word n-grams** (`n=1..10`) with Laplace add-1 smoothing and Katz-style backoff, and a **Tree-sitter Python AST path reranker** with prefix-aware syntax `ERROR` rejection, served through a lightweight FastAPI + Tab-to-accept web editor.

---

## Architecture

```mermaid
flowchart LR
    A["10 Python Repos<br/>(5,065 .py files)"] --> B["Tokenizer & 70/30 File Split<br/>(AST docstring strip, 0 overlap)"]
    B --> C1["Letter n-grams<br/>(n=1..10, greedy decode)"]
    B --> C2["Word n-grams<br/>(n=1..10, Laplace + backoff)"]
    B --> C3["AST Reranker<br/>(tree-sitter-python + ERROR probes)"]
    C1 --> D["Evaluation Harness<br/>(Top-1 Accuracy & Mean Levenshtein)"]
    C2 --> D
    C3 --> D
    D --> E["FastAPI Web Editor<br/>(Tab-to-accept ghost text & model toggle)"]
```

---

## Dataset & Split Statistics

All 10 repositories are cloned at pinned commit hashes documented in [`SOURCES.md`](SOURCES.md). Files yielding fewer than 2 normalized tokens after comment/docstring stripping (e.g., empty `__init__.py` or license-only files) are filtered prior to performing a deterministic, stratified **70/30 file-level split** (`seed=42`) to prevent any data leakage across train and test sets.

| Metric | Value | Notes |
| :--- | ---: | :--- |
| Source Repositories | `10` | Pinned commits in [`SOURCES.md`](SOURCES.md) |
| Total `.py` Files Discovered | `5,065` | Across all 10 cloned repositories |
| Skipped Files (`< 2` tokens) | `330` | Empty `__init__.py` / comment-only files |
| Training Split (70% by file) | `3,312` files (`2,014,763` tokens) | `data/train/` |
| Test Split (30% by file) | `1,423` files (`703,815` tokens) | `data/test/` (`702,392` eval positions) |
| Train / Test File Overlap | `0` | Verified by `test_split_has_zero_file_overlap` |

---

## Model Comparison Results

Every model is evaluated on exact **Top-1 Next-Token Accuracy** (higher is better) and **Mean Levenshtein Edit Distance** (lower is better) against the ground-truth next token.

| Model | Eval Positions | Top-1 Accuracy | Mean Levenshtein | Notes |
| :--- | ---: | ---: | ---: | :--- |
| **Best Letter (`n=10`)** | 702,392 | `49.87%` | `3.020` | Character-level autoregressive decode (`artifacts/letter_results.json`) |
| **Best Word (`n=10`)** *(Winner)* | 702,392 | **`63.75%`** | **`2.212`** | Laplace add-1 smoothing + backoff (`artifacts/word_results.json`) |
| **Word (`n=10`) — Matched Subset** | 50,170 | **`63.88%`** | **`2.203`** | Strided (`stride=14`) matched baseline for AST comparison |
| **AST Reranker v1 (`alpha=0.35`)** | 50,170 | `61.95%` | `2.382` | Initial `depth 2..4` paths + naive EOF `ERROR` rejection (`30.1%` AST coverage) |
| **AST Reranker v2 (`alpha=0.15`)** | 50,170 | `62.51%` | `2.291` | Added `depth=1` backoff (`95.3%` coverage) + prefix-completion probes (`artifacts/ast_results.json`) |

> **Selection Outcome:** `Word n=10` achieved the highest Top-1 accuracy (`63.75%` full / `63.88%` matched) and lowest Mean Levenshtein distance (`2.212` full / `2.203` matched), so `scripts/build_summary.py` automatically selects **`Word n=10`** as the winning model in the live web editor (with a one-click toggle to compare against **`Letter n=10`**).

---

## How to Run (Windows PowerShell)

```powershell
# 1. Create and activate the virtual environment (Python 3.12)
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Clone the 10 open-source repos into repos/ and record commit hashes in SOURCES.md
python scripts/setup_repos.py

# 3. Tokenize repos/**/*.py and create the leak-free 70/30 file-level split
python scripts/tokenize_dataset.py

# 4. Train and evaluate all three model families, then build artifacts/summary.json
python scripts/eval_letter_ngrams.py
python scripts/eval_word_ngrams.py
python scripts/eval_ast_model.py --max-test-positions 50000
python scripts/build_summary.py

# 5. Run the automated test suite (6/6 tests)
pytest -v

# 6. Launch the FastAPI completion server and Tab-to-accept web editor
uvicorn minicopilot.server:app --app-dir src --reload
```

Open **`http://127.0.0.1:8000`** in your browser. Type Python code to see inline ghost-text completions, press **`Tab`** to accept, and use the header toggle to switch between the **Winning (`Word n=10`)** and **Best Letter (`Letter n=10`)** models in real time.

---

## Known Limitations & Engineering Notes

All real engineering challenges, root causes, and mitigations encountered during development are documented in detail in [`PROBLEMS.md`](PROBLEMS.md). Key known limitations include:

- **Letter `n=2` Greedy Character Loops:** With only 1 character of context, greedy autoregressive decoding enters short character cycles without emitting the `' '` token delimiter, hitting `max_len=40` (`0.00%` Top-1, `39.147` Mean Levenshtein). Multi-character context (`n >= 3`) eliminates the cycles and climbs to `49.87%` at `n=10`.
- **Full-File AST Parser on Incomplete Prefixes:** `tree-sitter-python` parses complete files, so valid prefix-opening tokens (such as `x =`, `x.`, `x(`, `x +`) temporarily create EOF `ERROR` nodes before the rest of the expression is typed. Prefix-completion probes (`b" _"`, `b"_"`, `b" )"`, etc.) and `depth=1` path backoff raised AST coverage from `30.1%` to `95.3%` and reduced false-positive rejections from `14,306` to `8,466`, but `Word n=10` still slightly outperforms the reranker on Top-1 accuracy (`63.88%` vs `62.51%`).
- **Normalized Literal Placeholders:** String literals (including Python 3.12 PEP 701 f-strings) and numeric literals are normalized to `<STR>` and `<NUM>` during tokenization so models focus on structural syntax and identifiers rather than memorizing arbitrary literal values.
- **High-Order Context Sparsity:** To keep `n=1..10` training fast and memory-bounded on 2M+ tokens, singleton contexts (`min_count=2`) are pruned for `k >= 5` so rare long contexts cleanly back off to `k - 1`.

---

## Project Structure

```text
cosc329-minicopilot/
├── README.md
├── SOURCES.md                         # 10 cloned repos & pinned commit hashes
├── PROBLEMS.md                        # Engineering issues, root causes & resolutions
├── requirements.txt                   # Python dependencies
├── pytest.ini                         # Restricts pytest discovery to tests/
├── artifacts/
│   ├── letter_results.json            # Letter n=1..10 evaluation metrics
│   ├── word_results.json              # Word n=1..10 evaluation metrics
│   ├── ast_results.json               # AST reranker vs matched Word n=10 metrics
│   └── summary.json                   # Aggregated model comparison & winner selection
├── scripts/
│   ├── setup_repos.py                 # Clones the 10 repos and generates SOURCES.md
│   ├── tokenize_dataset.py            # AST-aware tokenizer & 70/30 file-level split
│   ├── eval_letter_ngrams.py          # Trains & evaluates Letter n=1..10
│   ├── eval_word_ngrams.py            # Trains & evaluates Word n=1..10
│   ├── eval_ast_model.py              # Trains & evaluates Tree-sitter AST reranker
│   └── build_summary.py               # Compares all models & writes summary.json
├── src/minicopilot/
│   ├── __init__.py
│   ├── tokenizer.py                   # Python 3.12 PEP 701 & docstring-aware tokenizer
│   ├── metrics.py                     # Top-1 accuracy & exact Mean Levenshtein harness
│   ├── server.py                      # FastAPI completion API & static web server
│   └── models/
│       ├── __init__.py
│       ├── letter_ngram.py            # Character-level n-gram model (n=1..10)
│       ├── word_ngram.py              # Word n-gram model (Laplace add-1 + backoff)
│       └── ast_model.py               # Tree-sitter AST path reranker & ERROR probes
├── tests/
│   └── test_pipeline.py               # 6 automated unit & integration tests
└── web/
    └── index.html                     # Minimal Tab-to-accept ghost-text web editor
```
