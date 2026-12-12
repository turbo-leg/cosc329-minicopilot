# COSC 329 Mini-Copilot

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Tree-sitter](https://img.shields.io/badge/Tree--sitter-Python%20AST-2E7D32)](https://tree-sitter.github.io/tree-sitter/)
[![pytest](https://img.shields.io/badge/pytest-14%2F14%20passing-brightgreen?logo=pytest&logoColor=white)](tests/test_pipeline.py)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Railway-1D4ED8?logo=railway&logoColor=white)](https://web-production-cf954d67.up.railway.app)

> **Live Demo:** Try the interactive Tab-to-accept web editor and live **Prediction Inspector** directly in your browser at **[https://web-production-cf954d67.up.railway.app](https://web-production-cf954d67.up.railway.app)** — toggle live between the empirical winner (**AST v3a + Word `n=10`**) and **Best Letter (`n=10`)**.

A solo Python code-completion engine built for **COSC 329: Learning Analytics (UBC Okanagan)** that predicts the next token at every truncated cursor position across 10 open-source Python repositories (`requests`, `flask`, `fastapi`, `click`, `rich`, `httpx`, `pydantic`, `jinja2`, `attrs`, `tqdm`). It systematically benchmarks character-level **Letter n-grams** (`n=1..10`), **Word n-grams** (`n=1..10`) with Laplace add-1 smoothing and Katz-style backoff, and a **Tree-sitter Python AST model** combining path reranking, in-file local symbol boosting, and controlled `ERROR`-node ablation — served through a FastAPI backend and Tab-to-accept web editor with a live **Prediction Inspector** (Top-5 probabilities, backoff order, AST ancestor path, detected local symbols, and Joint Expected Savings keystroke estimate).

---

## Architecture

```mermaid
flowchart LR
    A["10 Python Repos<br/>(5,065 .py files)"] --> B["Tokenizer & 70/30 File Split<br/>(AST docstring strip, 0 overlap)"]
    B --> C1["Letter n-grams<br/>(n=1..10, greedy decode)"]
    B --> C2["Word n-grams<br/>(n=1..10, Laplace + backoff)"]
    B --> C3["AST v3 Reranker<br/>(tree-sitter paths + local symbols)"]
    C1 --> D["Evaluation & Diagnostics<br/>(Top-1 Acc, Mean Levenshtein, Ablation)"]
    C2 --> D
    C3 --> D
    D --> E["FastAPI Web Editor + Inspector<br/>(Tab-to-accept, Top-5, AST path, JES)"]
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
| Train / Test File Overlap | `0` | Verified by `test_split_has_zero_file_overlap_and_ratio` |

---

## Model Comparison & Controlled 5-Way AST Ablation

Every model is evaluated on exact **Top-1 Next-Token Accuracy** (higher is better) and **Mean Levenshtein Edit Distance** (lower is better) against the ground-truth next token.

| Model | Eval Positions | Top-1 Accuracy | Mean Levenshtein | Notes |
| :--- | ---: | ---: | ---: | :--- |
| **Best Letter (`n=10`)** | 702,392 | `49.87%` | `3.020` | Character-level autoregressive decode ([`artifacts/letter_results.json`](artifacts/letter_results.json)) |
| **Best Word (`n=10`)** | 702,392 | `63.75%` | `2.212` | Laplace add-1 smoothing + backoff ([`artifacts/word_results.json`](artifacts/word_results.json)) |
| **Word (`n=10`) — Matched Subset** | 50,170 | `63.88%` | `2.203` | Strided (`stride=14`) matched baseline for controlled AST ablation |
| **AST v1 (`alpha=0.35`, naive `ERROR`)** | 50,170 | `61.95%` | `2.382` | Depth `2..4` paths (`30.1%` AST hit) + 14,306 false-positive EOF `ERROR` rejections |
| **AST v2 (`alpha=0.15`, prefix probes)** | 50,170 | `62.51%` | `2.291` | Added `depth=1` backoff (`95.3%` hit) + continuation probes (8,466 rejections) |
| **AST v3b (+Local Symbols +Targeted)** | 50,170 | `63.68%` | `2.220` | In-file symbol boost (`4,509` events) + closing-token `ERROR` filter (2,885 rejections) |
| **AST v3a (+Local Symbols, No Filter)** *(Winner)* | 50,170 | **`64.32%`** | **`2.183`** | **`+0.43 pp` Top-1 / `-0.020` edit vs. matched `Word n=10`** ([`artifacts/ablation_results.json`](artifacts/ablation_results.json)) |

> **Selection Outcome:** Adding `tree-sitter` in-file local symbol extraction (parameters, assignments, `self.<attr>`, loop targets, and import aliases) with adaptive backoff weighting (`AST v3a`) overtakes the strong `Word n=10` baseline on both metrics (**`64.32%` vs. `63.88%`** Top-1; **`2.183` vs. `2.203`** Mean Levenshtein), so [`scripts/build_summary.py`](scripts/build_summary.py) automatically selects **`AST + Word n=10`** as the winning model served in the live web editor.

### Diagnostic Figures

#### 1. Letter vs. Word N-Gram Scaling (`n = 1..10`)
![Letter vs Word N-Gram Scaling](artifacts/figures/ngram_curves.png)

#### 2. Controlled 5-Way AST Ablation Study
![Controlled 5-Way AST Ablation](artifacts/figures/ast_ablation.png)

#### 3. Per-Repository Generalization (All 10 Held-Out Repos)
![Per-Repository Accuracy](artifacts/figures/per_repo_accuracy.png)

#### 4. Token-Category Breakdown (Structural Syntax vs. Open-Vocabulary Identifiers)
![Token Category Breakdown](artifacts/figures/token_category_breakdown.png)

---

## Feature-to-File Mapping & Project Status

This table maps every originally planned feature directly to its implementation files, verification artifacts, and current status:

| Planned Feature | Implementation File(s) | Artifacts / Evidence | Status |
| :--- | :--- | :--- | :--- |
| **1. 10-Repo Dataset Acquisition & Commit Pinning** | [`scripts/setup_repos.py`](scripts/setup_repos.py) | [`SOURCES.md`](SOURCES.md) | Completed & Verified |
| **2. Python 3.12 Tokenizer & Leak-Free 70/30 File Split** | [`src/minicopilot/tokenizer.py`](src/minicopilot/tokenizer.py), [`scripts/tokenize_dataset.py`](scripts/tokenize_dataset.py) | `data/split_manifest.json` (`0` overlap) | Completed & Verified |
| **3. Letter N-Gram Models (`n=1..10`)** | [`src/minicopilot/models/letter_ngram.py`](src/minicopilot/models/letter_ngram.py), [`scripts/eval_letter_ngrams.py`](scripts/eval_letter_ngrams.py) | [`artifacts/letter_results.json`](artifacts/letter_results.json) | Completed & Verified |
| **4. Word N-Gram Models (`n=1..10`, Laplace + Backoff)** | [`src/minicopilot/models/word_ngram.py`](src/minicopilot/models/word_ngram.py), [`scripts/eval_word_ngrams.py`](scripts/eval_word_ngrams.py) | [`artifacts/word_results.json`](artifacts/word_results.json) | Completed & Verified |
| **5. Tree-sitter AST Model & 5-Way Ablation** | [`src/minicopilot/models/ast_model.py`](src/minicopilot/models/ast_model.py), [`scripts/eval_ast_model.py`](scripts/eval_ast_model.py), [`scripts/eval_ast_ablation.py`](scripts/eval_ast_ablation.py) | [`artifacts/ast_results.json`](artifacts/ast_results.json), [`artifacts/ablation_results.json`](artifacts/ablation_results.json) | Completed & Verified |
| **6. Evaluation Harness & Diagnostic Charts** | [`src/minicopilot/metrics.py`](src/minicopilot/metrics.py), [`scripts/build_summary.py`](scripts/build_summary.py), [`scripts/analyze_results.py`](scripts/analyze_results.py) | [`artifacts/summary.json`](artifacts/summary.json), [`artifacts/diagnostic_breakdown.json`](artifacts/diagnostic_breakdown.json), `artifacts/figures/*.png` | Completed & Verified |
| **7. FastAPI Editor, Model Toggle & Prediction Inspector** | [`src/minicopilot/server.py`](src/minicopilot/server.py), [`web/index.html`](web/index.html), [`Dockerfile`](Dockerfile) | Live at [Railway Demo](https://web-production-cf954d67.up.railway.app) | Completed & Deployed |
| **8. Automated Test Suite (14 Unit & Integration Tests)** | [`tests/test_pipeline.py`](tests/test_pipeline.py), [`pytest.ini`](pytest.ini) | `pytest -v` (`14/14` passing) | Completed & Verified |

---

## Testing Criteria & Test Cases

All automated tests live in [`tests/test_pipeline.py`](tests/test_pipeline.py) and run via `pytest -v`. Model-level test data comes from the held-out 30% file split (`1,423` files, `702,392` truncated positions) derived from the pinned repositories in [`SOURCES.md`](SOURCES.md).

| Test Case / Criterion | Scope | What It Verifies | Status |
| :--- | :--- | :--- | :--- |
| `test_tokenizer_rules` | Unit | Drops module/function docstrings & comments; normalizes strings & PEP 701 f-strings to `<STR>`, numbers to `<NUM>`; keeps `<NEWLINE>` | Pass |
| `test_tokenizer_partial_prefix_strips_synthetic_newline` | Regression | Confirms `allow_partial=True` strips Python's synthetic EOF `<NEWLINE>` on mid-line prefixes (`for i in `, `self.`, `import `) while preserving real `\n` | Pass |
| `test_metrics_exact` | Unit | Verifies `levenshtein_distance` matches reference DP and `evaluate_predictions` computes exact Top-1 & mean edit distance | Pass |
| `test_split_has_zero_file_overlap_and_ratio` | Data Integrity | Confirms `overlap_count == 0` and train share is within `[0.68, 0.72]` in `data/split_manifest.json` | Pass |
| `test_letter_model_nonempty_and_loop_guard` | Unit | Confirms `n=1` never emits empty strings and `max_len=40` bounds autoregressive character decoding | Pass |
| `test_word_model_laplace_and_backoff` | Unit | Confirms exact Laplace add-1 probability `(C + 1) / (N + V)` and multi-level backoff (`n=4 → 3`) | Pass |
| `test_ast_local_symbol_extraction` | Unit | Confirms `extract_local_symbols` captures params, assignments, `self.attr`, loop targets, and import aliases while excluding `self`/`cls` | Pass |
| `test_ast_error_rejection_and_prefix_probes` | Unit | Confirms `tree-sitter` flags `return )` (`ERROR > 0`) and passes valid `return x` (`ERROR == 0`) | Pass |
| `test_ast_v3_symbol_boost_reranking` | Unit | Confirms `symbol_boost > 0` promotes an in-scope local variable over a globally more frequent identifier | Pass |
| `test_format_insertion_spacing` | Unit | Confirms clean spacing between alphanumeric tokens, after commas, and newline mapping | Pass |
| `test_jes_score_formula` | Unit | Confirms Joint Expected Savings formula `p * len(suggestion) - (1 - p) * 1.0` | Pass |
| `test_fastapi_home_and_info_endpoints` | Integration | Confirms `GET /` serves the Prediction Inspector UI and `GET /api/info` returns winner summary | Pass |
| `test_fastapi_complete_winner_inspector_schema` | Integration | Confirms `POST /api/complete` (`winner`) returns `top_candidates` (1–5), `backoff_order >= 1`, `ast_path`, `local_symbols`, and `jes_score` | Pass |
| `test_fastapi_complete_letter_mode` | Integration | Confirms `POST /api/complete` (`letter`) returns `letter_n10` predictions cleanly | Pass |
| **Model-Level Benchmark Criterion** | Full Test Split | Held-out Top-1 Accuracy & Mean Levenshtein across all `702,392` positions (`50,170` strided for AST ablation) in `artifacts/*.json` | Pass (`64.32%` Winner) |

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

# 4. Train and evaluate all three model families + 5-way AST ablation, then build summary.json
python scripts/eval_letter_ngrams.py
python scripts/eval_word_ngrams.py
python scripts/eval_ast_model.py --max-test-positions 50000
python scripts/eval_ast_ablation.py
python scripts/build_summary.py

# (Optional) Regenerate the 4 diagnostic figures in artifacts/figures/
pip install matplotlib
python scripts/analyze_results.py

# 5. Run the automated test suite (14/14 tests)
pytest -v

# 6. Launch the FastAPI completion server and Tab-to-accept web editor
uvicorn minicopilot.server:app --app-dir src --reload
```

Open **`http://127.0.0.1:8000`** in your browser. Type Python code to see inline ghost-text completions, press **`Tab`** to accept, use the header toggle to switch between **Winning (`AST + Word n=10`)** and **Best Letter (`n=10`)**, and inspect live **Top-5 candidates, backoff order, AST ancestor path, in-file local symbols, and JES keystroke savings** in the collapsible **Prediction Inspector**.

---

## Known Limitations & Bug Status

All bugs encountered during development have been **resolved and regression-tested** (see [`PROBLEMS.md`](PROBLEMS.md) for full root-cause logs of Issues #1–#9). Remaining inherent modeling limitations are documented transparently:

- **Letter `n=2` and `n=3` Greedy Character Loops:** With only 1–2 characters of context, greedy autoregressive decoding enters short character cycles without emitting the `' '` token delimiter, hitting `max_len=40` (`n=2`: `0.00%` Top-1, `39.147` Mean Levenshtein; `n=3`: `11.57%`, `16.340`). Larger context (`n >= 4`) breaks the cycles and climbs to `49.87%` at `n=10`.
- **Full-File AST `ERROR` Filtering on Truncated Prefixes:** Our 5-way ablation proves that even targeted closing-token `ERROR` rejection (`AST v3b`: `63.68%`) underperforms `AST v3a` without `ERROR` filtering (`64.32%`) by `-0.64 pp` because full-file parsers misflag valid partial syntax at EOF.
- **Open-Vocabulary Identifiers:** Per-category diagnostics show that `Word n=10` achieves `86.1%` on `<STR>`, `82.9%` on `<NEWLINE>`, and `71.9%` on punctuation/operators, but only `38.2%` (`5.32` Levenshtein) on open-vocabulary identifiers (`26.9%` of test tokens). In-file symbol boosting (`AST v3a`) addresses part of this gap, while cross-file symbol resolution and neural encoders remain natural next steps.
- **Normalized Literal Placeholders:** String literals (including Python 3.12 PEP 701 f-strings) and numeric literals are normalized to `<STR>` and `<NUM>` during tokenization so models learn structural syntax rather than memorizing literal values.

---

## Project Structure

```text
cosc329-minicopilot/
├── README.md
├── SOURCES.md                             # 10 cloned repos & pinned commit hashes
├── PROBLEMS.md                            # Engineering issues #1–#9, root causes & resolutions
├── requirements.txt                       # Runtime & test Python dependencies
├── pytest.ini                             # Restricts pytest discovery to tests/
├── Dockerfile                             # Container recipe for Railway live demo
├── artifacts/
│   ├── letter_results.json                # Letter n=1..10 evaluation metrics
│   ├── word_results.json                  # Word n=1..10 evaluation metrics
│   ├── ast_results.json                   # Best AST model vs matched Word n=10 metrics
│   ├── ablation_results.json              # Controlled 5-way AST ablation results
│   ├── diagnostic_breakdown.json          # Per-repo & per-token-category diagnostics
│   ├── summary.json                       # Aggregated model comparison & winner selection
│   └── figures/
│       ├── ngram_curves.png               # Letter vs Word n=1..10 scaling chart
│       ├── ast_ablation.png               # 5-way AST ablation comparison chart
│       ├── per_repo_accuracy.png          # Per-repository generalization chart
│       └── token_category_breakdown.png   # Token-category accuracy & corpus share chart
├── scripts/
│   ├── setup_repos.py                     # Clones the 10 repos and generates SOURCES.md
│   ├── tokenize_dataset.py                # AST-aware tokenizer & 70/30 file-level split
│   ├── eval_letter_ngrams.py              # Trains & evaluates Letter n=1..10
│   ├── eval_word_ngrams.py                # Trains & evaluates Word n=1..10
│   ├── eval_ast_model.py                  # Trains & evaluates Tree-sitter AST reranker
│   ├── eval_ast_ablation.py               # Runs controlled 5-way AST ablation study
│   ├── build_summary.py                   # Compares all models & writes summary.json
│   └── analyze_results.py                 # Computes diagnostics & generates 4 PNG charts
├── src/minicopilot/
│   ├── __init__.py
│   ├── tokenizer.py                       # Python 3.12 PEP 701 & docstring-aware tokenizer
│   ├── metrics.py                         # Top-1 accuracy & exact Mean Levenshtein harness
│   ├── server.py                          # FastAPI completion API + Prediction Inspector + JES
│   └── models/
│       ├── __init__.py
│       ├── letter_ngram.py                # Character-level n-gram model (n=1..10)
│       ├── word_ngram.py                  # Word n-gram model (Laplace add-1 + backoff)
│       └── ast_model.py                   # Tree-sitter AST paths, local symbols & ERROR modes
├── tests/
│   └── test_pipeline.py                   # 14 automated unit & integration tests
└── web/
    └── index.html                         # Tab-to-accept editor + live Prediction Inspector
```
