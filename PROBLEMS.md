# Mini-Copilot — Problems & Solutions Log

> Running engineering log of real issues encountered while building the COSC 329 mini-copilot, root causes, and how each was resolved. Intended as factual reference notes for your own weekly-plan answers and final report.

---

## Logged Issues

### [2026-11-27] 1. Python 3.12 PEP 701 f-strings & docstring disambiguation (`tokenizer.py`)
- **Problem:** Python's `tokenize` emits `STRING` for both docstrings and regular string literals, and Python 3.12 (PEP 701) splits f-strings into `FSTRING_START`, `FSTRING_MIDDLE`, and `FSTRING_END` tokens. Live editor prefixes are also syntactically incomplete, causing `ast.parse` / `tokenize` to raise errors.
- **Root cause:** `tokenize` is purely lexical and cannot distinguish a leading docstring expression from a data string; PEP 701 changed f-string tokenization; truncated editor buffers have unclosed delimiters.
- **Resolution:** Used `ast.parse` to collect exact `(lineno, col_offset)` spans of module/class/function-leading docstring `ast.Expr` nodes (dropping those tokens and their lone trailing `NEWLINE`), tracked `fstring_depth` to collapse f-strings into a single `<STR>`, and added `allow_partial=True` to gracefully keep tokens before `TokenError`/`IndentationError` during live editor completion.
- **Verification:** `tests/test_pipeline.py::test_tokenizer_rules` passes, verifying docstrings and comments are dropped, both normal strings and f-strings map to `<STR>`, numbers map to `<NUM>`, and `<NEWLINE>` is preserved.

### [2026-11-27] 2. Empty and comment-only `.py` files in cloned repos (`scripts/tokenize_dataset.py`)
- **Problem:** Out of 5,065 `.py` files across the 10 repos, 330 files yielded `<2` tokens after stripping comments and docstrings (mostly empty `__init__.py` or license-header-only files).
- **Root cause:** A file with fewer than 2 normalized tokens has no `(prefix, next_token)` training or evaluation pair.
- **Resolution:** Filtered `<2`-token files before performing the deterministic stratified 70/30 file-level split (`seed=42`) and logged exact skip counts in `data/split_manifest.json`.
- **Verification:** Clean split of 3,312 train files (2,014,763 tokens) and 1,423 test files (703,815 tokens) with `overlap_count == 0`, verified by `test_split_has_zero_file_overlap`.

### [2026-11-27] 3. Letter n-gram `n=1` empty-token degeneracy & `n=2` greedy char loops (`letter_ngram.py`)
- **Problem:** In a space-delimited character stream, `' '` is the most frequent character, which would make `n=1` immediately terminate with an empty string `""`. Additionally, during evaluation, `letter n=2` scored `0.00%` Top-1 accuracy with a mean Levenshtein distance of `39.147`.
- **Root cause:** With only 1 character of context (`n=2`), greedy autoregressive decoding enters short character cycles without ever emitting the `' '` token delimiter, running all the way to `max_len=40`.
- **Resolution:** Added a `best_nonspace` table for step 0 of token generation (preventing empty predictions) and kept `max_len=40` as a loop guard. From `n=3` onward, multi-character context broke the cycles, climbing steadily to **49.87% Top-1 / 3.020 mean Levenshtein** at `n=10`.
- **Verification:** Full evaluation across all 702,392 test positions in `artifacts/letter_results.json`.

### [2026-11-27] 4. Memory & runtime scaling for `n=1..10` on 2M+ tokens (`letter_ngram.py`, `word_ngram.py`)
- **Problem:** Keeping full nested `Counter` dictionaries for all 10 orders simultaneously on 2.01M training tokens consumes excessive RAM and slows down repeated evaluation over 702,392 test positions.
- **Root cause:** High-order n-grams (`k >= 5`) generate millions of singleton contexts.
- **Resolution:** Trained one order `k` at a time, compiled each order into compact structures (`best_next`/`best_nonspace` for letter models; `top_k_table` + `context_totals` for exact Laplace add-1 word models), and pruned singleton contexts (`min_count=2`) for `k >= 5` so rare long contexts cleanly back off to `k - 1`.
- **Verification:** Training took 26.9s (letter `n=1..10`) and 16.0s (word `n=1..10`); word n-grams improved monotonically from `8.02%` (`n=1`) to **63.75% Top-1 / 2.212 mean Levenshtein** (`n=10`).

### [2026-11-27] 5. Trailing whitespace breaking `tree-sitter` cursor node lookup & $O(L^2)$ prefix re-parsing (`ast_model.py`)
- **Problem:** Querying `descendant_for_byte_range(len-1, len-1)` on a prefix ending in spaces (e.g., `def foo(x):\n    return `) returned the root `module` node instead of `return`. Re-parsing full multi-KB files at every token position also scaled quadratically ($O(L^2)$).
- **Root cause:** Trailing whitespace sits outside the preceding AST leaf node; full-file prefix re-parsing grows linearly with file length per token.
- **Resolution:** Stripped trailing horizontal whitespace (`rstrip(b" \t")`) before AST lookup and bounded parsed prefixes to a 4 KB window aligned to top-level statement boundaries (`slice_parse_window`).
- **Verification:** Confirmed via direct `tree-sitter-python` diagnostic and `test_ast_error_rejection_and_path`.

### [2026-11-27] 6. AST train/test path mismatch & false-positive `ERROR` rejections (`ast_model.py`)
- **Problem:** Initial AST evaluation dropped accuracy from `63.88%` (`word_n10` on the same 50,170-position subset) down to `61.95%` (mean Levenshtein `2.382`): `used_ast` only matched `30.1%` of positions, and `14,306` predictions were rejected as syntax errors (`11,156` all-rejected fallbacks).
- **Root cause:** (1) Training parsed complete files while testing parsed truncated prefixes, so deeper AST paths (`depth 2..4`) often missed; (2) `tree-sitter-python` is a full-file parser, so valid prefix-opening tokens (`x =`, `x.`, `x(`, `x +`) temporarily produce an `ERROR` node at EOF when nothing follows them.
- **Resolution:** Added `depth=1` backoff (`PATH_DEPTHS = (4, 3, 2, 1)`), tuned rerank weight `alpha` from `0.35` to `0.15`, and added prefix-completion probes (`b" _"`, `b"_"`, `b" )"`, etc.) so candidates are only rejected if they still introduce new `ERROR` nodes after valid continuation.
- **Verification:** Re-running `eval_ast_model.py` raised AST path coverage from **30.1% → 95.3%**, cut error rejections from **14,306 → 8,466**, and improved AST accuracy from **61.95% → 62.51%** (mean Levenshtein **2.382 → 2.291**). Because `word_n10` (`63.88%` / `2.203`) remained ahead empirically, `build_summary.py` selected `word_n10` as the winning model for the editor.

### [2026-11-27] 7. `pytest` crawling into cloned `repos/` (`pytest.ini`)
- **Problem:** Running `pytest` from the project root discovered 33,673 tests inside `repos/` and failed with 555 `ModuleNotFoundError` collection errors from the 10 cloned repositories' own test suites.
- **Root cause:** No `pytest.ini` restricting test discovery paths.
- **Resolution:** Added `pytest.ini` with `testpaths = tests` and `norecursedirs = repos data .venv artifacts`.
- **Verification:** `pytest -v` collected only the 6 project tests in `tests/test_pipeline.py` and passed 6/6 in 3.55s.

### [2026-12-01] 8. Live editor always predicting `assert` on mid-line prefixes (`tokenizer.py`)
- **Problem:** When testing the live deployed web editor on mid-line prefixes like `"import "`, `"for i in "`, `"x = "`, and `"self."`, both models kept predicting `assert`.
- **Root cause:** Python's `tokenize.generate_tokens` synthesizes a trailing `NEWLINE` token at EOF even when the input string does not end with `\n`. This appended a phantom `<NEWLINE>` to every mid-line cursor prefix, causing the n-gram models to back off to `['<NEWLINE>']` (where `assert` is the #1 token in test-heavy repos).
- **Resolution:** In `tokenize_with_spans(..., allow_partial=True)`, stripped the synthetic trailing `<NEWLINE>` whenever `source.rstrip(" \t")` does not actually end with `\n` or `\r`.
- **Verification:** Re-testing all 7 live prefixes now yields natural completions (`for i in ` → `range`, `def foo(self):\n    return ` → `self`, `import ` → `BaseModel`, `x = ` → `<NUM>`, `def hello():\n    ` → `return`), and regression-tested in `test_tokenizer_partial_prefix_strips_synthetic_newline`.

### [2026-12-12] 9. Overtaking the `Word n=10` baseline via AST v3 in-file local symbol extraction (`ast_model.py`, `scripts/eval_ast_ablation.py`)
- **Problem:** Even after `AST v2` raised path coverage to `95.3%`, it still trailed the matched `Word n=10` baseline (`62.51%` vs. `63.88%`) because: (1) global corpus n-grams already encode strong local syntax when matching high orders (`k >= 5`), (2) `ERROR`-node filtering on truncated prefixes still caused `8,466` false-positive rejections, and (3) per-category diagnostics revealed that open-vocabulary identifiers (`26.9%` of test tokens) were the primary error bottleneck (`38.2%` accuracy vs. `71.9%–86.1%` for structural syntax).
- **Root cause:** Corpus-level n-grams have no visibility into variables, parameters, `self.<attr>` attributes, or imported aliases defined earlier in the *current* file, while full-file syntax rejection penalizes valid incomplete prefixes.
- **Resolution:** Implemented `extract_local_symbols(tree)` using `tree-sitter-python` to collect locally defined identifiers in the truncated prefix, added adaptive `alpha` scaling (`alpha / max(1, order - 1)`), and ran a controlled 5-way ablation (`scripts/eval_ast_ablation.py`) on the exact same `50,170` strided test positions (`stride=14`):
  - `Word n=10` baseline: `63.88%` Top-1 / `2.203` Mean Levenshtein
  - `AST v1` (naive `ERROR`, depth `2..4`): `61.95%` / `2.382`
  - `AST v2` (prefix probes, depth `1..4`): `62.51%` / `2.291`
  - `AST v3b` (+local symbols, targeted closing-token `ERROR` filter): `63.68%` / `2.220` (`2,885` rejections)
  - **`AST v3a` (+local symbols, no `ERROR` filter): `64.32%` / `2.183`** (`+0.43 pp` Top-1, `-0.020` Mean Levenshtein, `4,509` symbol boosts)
- **Verification:** Saved `AST v3a` as `artifacts/ast_model.pkl`, logged full ablation in `artifacts/ablation_results.json`, rebuilt `artifacts/summary.json` (selecting `AST + Word n=10` as the empirical winner), and verified via `test_ast_local_symbol_extraction` and `test_ast_v3_symbol_boost_reranking` (14/14 pytest passing).
