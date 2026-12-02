"""Walk repos/**/*.py, tokenize, and split 70/30 BY FILE into data/train/ and data/test/."""

from __future__ import annotations

import json
import random
import shutil
import sys
import tokenize
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from minicopilot.tokenizer import tokenize_with_spans

REPOS_DIR = PROJECT_ROOT / "repos"
DATA_DIR = PROJECT_ROOT / "data"
TRAIN_DIR = DATA_DIR / "train"
TEST_DIR = DATA_DIR / "test"
SPLIT_SEED = 42
TRAIN_RATIO = 0.70


def safe_filename(rel_path: Path) -> str:
    """Turn a relative repo path into a flat, collision-free JSON filename."""
    return "__".join(rel_path.with_suffix("").parts) + ".json"


def read_python_source(path: Path) -> str:
    """Read a Python file respecting PEP 263 encoding declarations, falling back to UTF-8."""
    try:
        with tokenize.open(path) as f:
            return f.read()
    except (SyntaxError, LookupError, UnicodeDecodeError):
        return path.read_text(encoding="utf-8", errors="strict")


def main() -> int:
    if not REPOS_DIR.exists():
        print(f"[error] {REPOS_DIR} not found. Run scripts/setup_repos.py first.", file=sys.stderr)
        return 1

    # Clean previous split so re-runs are deterministic
    for d in (TRAIN_DIR, TEST_DIR):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    py_files = sorted(REPOS_DIR.rglob("*.py"))
    print(f"[scan] Found {len(py_files)} .py files in {REPOS_DIR}")

    by_repo: dict[str, list[dict]] = defaultdict(list)
    skipped: dict[str, int] = defaultdict(int)
    skipped_examples: list[dict[str, str]] = []

    for py_path in py_files:
        rel_path = py_path.relative_to(REPOS_DIR)
        repo_name = rel_path.parts[0]
        try:
            source = read_python_source(py_path)
            token_spans = tokenize_with_spans(source, allow_partial=False)
        except Exception as exc:
            reason = type(exc).__name__
            skipped[reason] += 1
            if len(skipped_examples) < 15:
                skipped_examples.append({"path": rel_path.as_posix(), "error": f"{reason}: {exc}"})
            continue

        if len(token_spans) < 2:
            skipped["TooShort(<2 tokens)"] += 1
            continue

        by_repo[repo_name].append(
            {
                "repo": repo_name,
                "rel_path": rel_path.as_posix(),
                "tokens": [t.token for t in token_spans],
                "spans": [[t.start_byte, t.end_byte] for t in token_spans],
            }
        )

    rng = random.Random(SPLIT_SEED)
    train_files: list[str] = []
    test_files: list[str] = []
    train_tokens = 0
    test_tokens = 0
    per_repo_stats: dict[str, dict[str, int]] = {}

    for repo_name in sorted(by_repo.keys()):
        items = by_repo[repo_name]
        rng.shuffle(items)
        split_idx = int(len(items) * TRAIN_RATIO)
        repo_train = items[:split_idx]
        repo_test = items[split_idx:]

        for rec in repo_train:
            out_path = TRAIN_DIR / safe_filename(Path(rec["rel_path"]))
            out_path.write_text(json.dumps(rec), encoding="utf-8")
            train_files.append(rec["rel_path"])
            train_tokens += len(rec["tokens"])

        for rec in repo_test:
            out_path = TEST_DIR / safe_filename(Path(rec["rel_path"]))
            out_path.write_text(json.dumps(rec), encoding="utf-8")
            test_files.append(rec["rel_path"])
            test_tokens += len(rec["tokens"])

        per_repo_stats[repo_name] = {
            "train_files": len(repo_train),
            "test_files": len(repo_test),
            "train_tokens": sum(len(r["tokens"]) for r in repo_train),
            "test_tokens": sum(len(r["tokens"]) for r in repo_test),
        }

    # Explicit leak check
    overlap = set(train_files) & set(test_files)
    assert len(overlap) == 0, f"File overlap detected: {overlap}"

    manifest = {
        "seed": SPLIT_SEED,
        "train_ratio": TRAIN_RATIO,
        "total_discovered_py": len(py_files),
        "train_files": len(train_files),
        "test_files": len(test_files),
        "train_tokens": train_tokens,
        "test_tokens": test_tokens,
        "overlap_count": len(overlap),
        "skipped_counts": dict(skipped),
        "skipped_examples": skipped_examples,
        "per_repo": per_repo_stats,
    }
    manifest_path = DATA_DIR / "split_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(
        f"[ok] Split complete: {len(train_files)} train files ({train_tokens:,} tokens) / "
        f"{len(test_files)} test files ({test_tokens:,} tokens). Overlap: {len(overlap)}"
    )
    if skipped:
        print(f"[info] Skipped files: {dict(skipped)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
