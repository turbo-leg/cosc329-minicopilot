# COSC 329 Mini-Copilot

Solo Python code-completion project predicting the next token at every truncated position across 10 open-source Python repositories (`requests`, `flask`, `fastapi`, `click`, `rich`, `httpx`, `pydantic`, `jinja2`, `attrs`, `tqdm`).

## Quickstart

```powershell
# 1. Activate environment
.\.venv\Scripts\Activate.ps1

# 2. Clone the 10 repos into repos/ and record commit hashes in SOURCES.md
python scripts/setup_repos.py

# 3. Tokenize repos/**/*.py and split 70/30 BY FILE into data/train/ and data/test/
python scripts/tokenize_dataset.py

# 4. Train & evaluate models in order
python scripts/eval_letter_ngrams.py
python scripts/eval_word_ngrams.py
python scripts/eval_ast_model.py --max-test-positions 50000
python scripts/build_summary.py

# 5. Run tests
pytest

# 6. Launch the web editor (Tab to accept, toggle Winning vs Best Letter model)
uvicorn minicopilot.server:app --app-dir src --reload
```

Then open `http://127.0.0.1:8000` in your browser.
