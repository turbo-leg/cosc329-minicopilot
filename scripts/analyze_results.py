"""Compute per-repo and per-token-category diagnostics and generate 4 publication-grade figures."""

from __future__ import annotations

import json
import keyword
import sys
import time
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from minicopilot.metrics import evaluate_predictions
from minicopilot.models.word_ngram import WordNGramModel
from minicopilot.tokenizer import NEWLINE_TOKEN, NUM_TOKEN, STR_TOKEN

DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
FIGURES_DIR = ARTIFACTS_DIR / "figures"

PY_KEYWORDS = frozenset(keyword.kwlist)

# Consistent publication-ready palette (light theme for PDF reports & GitHub README)
PALETTE = {
    "navy": "#1E293B",
    "slate": "#475569",
    "muted": "#94A3B8",
    "grid": "#E2E8F0",
    "blue": "#0284C7",
    "emerald": "#059669",
    "amber": "#D97706",
    "rose": "#DC2626",
    "indigo": "#4F46E5",
    "teal": "#0D9488",
}


def configure_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "axes.titlesize": 12.5,
            "axes.titleweight": "bold",
            "axes.titlecolor": PALETTE["navy"],
            "axes.labelsize": 10.5,
            "axes.labelcolor": PALETTE["slate"],
            "xtick.color": PALETTE["slate"],
            "ytick.color": PALETTE["slate"],
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#E2E8F0",
            "legend.fontsize": 9.5,
            "font.family": "DejaVu Sans",
        }
    )


def categorize_token(tok: str) -> str:
    if tok == NEWLINE_TOKEN:
        return "Newline (<NEWLINE>)"
    if tok == STR_TOKEN:
        return "String (<STR>)"
    if tok == NUM_TOKEN:
        return "Number (<NUM>)"
    if tok in PY_KEYWORDS:
        return "Python Keywords"
    if tok.isidentifier():
        return "Identifiers"
    return "Punctuation & Ops"


def compute_diagnostics() -> dict:
    t0 = time.perf_counter()
    print("[diag] Loading best_word_model.pkl and test split...")
    word_model = WordNGramModel.load(ARTIFACTS_DIR / "best_word_model.pkl")
    test_files = sorted((DATA_DIR / "test").glob("*.json"))

    repo_pairs: dict[str, list[tuple[str, str]]] = defaultdict(list)
    cat_pairs: dict[str, list[tuple[str, str]]] = defaultdict(list)
    total_positions = 0

    for p in test_files:
        rec = json.loads(p.read_text(encoding="utf-8"))
        repo = rec["repo"]
        tokens: list[str] = rec["tokens"]
        for i in range(1, len(tokens)):
            start = max(0, i - (word_model.n - 1))
            pred = word_model.predict_next_token(tokens[start:i])
            gold = tokens[i]
            repo_pairs[repo].append((pred, gold))
            cat_pairs[categorize_token(gold)].append((pred, gold))
            total_positions += 1

    per_repo = []
    for repo, pairs in sorted(repo_pairs.items()):
        ev = evaluate_predictions(repo, pairs)
        per_repo.append(
            {
                "repo": repo,
                "positions": ev.total_predictions,
                "top1_accuracy": round(ev.top1_accuracy, 6),
                "mean_levenshtein": round(ev.mean_levenshtein, 6),
            }
        )
    per_repo.sort(key=lambda r: r["top1_accuracy"], reverse=True)

    per_category = []
    for cat, pairs in sorted(cat_pairs.items()):
        ev = evaluate_predictions(cat, pairs)
        per_category.append(
            {
                "category": cat,
                "positions": ev.total_predictions,
                "share": round(ev.total_predictions / max(1, total_positions), 6),
                "top1_accuracy": round(ev.top1_accuracy, 6),
                "mean_levenshtein": round(ev.mean_levenshtein, 6),
            }
        )
    per_category.sort(key=lambda r: r["top1_accuracy"], reverse=True)

    out = {
        "model": f"word_n{word_model.n}",
        "total_test_positions": total_positions,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "per_repo": per_repo,
        "per_category": per_category,
    }
    (ARTIFACTS_DIR / "diagnostic_breakdown.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8"
    )
    print(f"[diag] Computed diagnostics on {total_positions:,} positions in {out['elapsed_seconds']}s")
    return out


def plot_ngram_curves() -> None:
    letter = json.loads((ARTIFACTS_DIR / "letter_results.json").read_text(encoding="utf-8"))
    word = json.loads((ARTIFACTS_DIR / "word_results.json").read_text(encoding="utf-8"))

    ns = [r["n"] for r in word["results"]]
    w_acc = [r["top1_accuracy"] * 100 for r in word["results"]]
    w_lev = [r["mean_levenshtein"] for r in word["results"]]
    l_acc = [r["top1_accuracy"] * 100 for r in letter["results"]]
    l_lev = [r["mean_levenshtein"] for r in letter["results"]]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8), dpi=300)

    # Panel 1: Top-1 Accuracy
    ax1.plot(ns, w_acc, marker="o", lw=2.4, color=PALETTE["blue"], label="Word n-gram (Laplace + backoff)")
    ax1.plot(ns, l_acc, marker="s", lw=2.4, color=PALETTE["amber"], label="Letter n-gram (char-by-char)")
    ax1.set_title("Top-1 Next-Token Accuracy (n = 1..10)")
    ax1.set_xlabel("Order n")
    ax1.set_ylabel("Top-1 Accuracy (%)")
    ax1.set_xticks(ns)
    ax1.set_ylim(-3, 73)
    ax1.grid(True, linestyle="--", alpha=0.6, color=PALETTE["grid"])
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    ax1.annotate(
        f"Word n=10: {w_acc[-1]:.2f}%",
        xy=(10, w_acc[-1]),
        xytext=(6.6, 68.5),
        fontsize=9,
        fontweight="bold",
        color=PALETTE["blue"],
        arrowprops=dict(arrowstyle="->", color=PALETTE["blue"], lw=1.2),
    )
    ax1.annotate(
        f"Letter n=10: {l_acc[-1]:.2f}%",
        xy=(10, l_acc[-1]),
        xytext=(6.6, 26.5),
        fontsize=9,
        fontweight="bold",
        color=PALETTE["amber"],
        arrowprops=dict(arrowstyle="->", color=PALETTE["amber"], lw=1.2),
    )
    ax1.annotate(
        "n=2 loop: 0.00%",
        xy=(2, l_acc[1]),
        xytext=(3.2, 2.5),
        fontsize=8.5,
        color=PALETTE["rose"],
        arrowprops=dict(arrowstyle="->", color=PALETTE["rose"], lw=1.1),
    )
    ax1.legend(loc="lower right")

    # Panel 2: Mean Levenshtein Distance (clip visual y-axis to 7.0 and annotate n=2,3 outliers)
    l_lev_clipped = [min(v, 7.0) for v in l_lev]
    ax2.plot(ns, w_lev, marker="o", lw=2.4, color=PALETTE["blue"], label="Word n-gram")
    ax2.plot(ns, l_lev_clipped, marker="s", lw=2.4, color=PALETTE["amber"], label="Letter n-gram")
    ax2.scatter([2, 3], [l_lev_clipped[1], l_lev_clipped[2]], color=PALETTE["rose"], s=65, zorder=5)
    ax2.set_title("Mean Levenshtein Edit Distance (Lower is Better)")
    ax2.set_xlabel("Order n")
    ax2.set_ylabel("Mean Edit Distance (chars)")
    ax2.set_xticks(ns)
    ax2.set_ylim(1.5, 7.6)
    ax2.grid(True, linestyle="--", alpha=0.6, color=PALETTE["grid"])
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    ax2.annotate(
        f"Clipped outliers (greedy char loops):\nn=2: {l_lev[1]:.2f}  |  n=3: {l_lev[2]:.2f}",
        xy=(2.5, 7.0),
        xytext=(4.1, 6.25),
        fontsize=8.5,
        fontweight="bold",
        color=PALETTE["rose"],
        bbox=dict(boxstyle="round,pad=0.35", fc="#FEF2F2", ec="#FECACA"),
        arrowprops=dict(arrowstyle="->", color=PALETTE["rose"], lw=1.2),
    )
    ax2.annotate(
        f"Word n=10: {w_lev[-1]:.3f}",
        xy=(10, w_lev[-1]),
        xytext=(6.6, 1.85),
        fontsize=9,
        fontweight="bold",
        color=PALETTE["blue"],
        arrowprops=dict(arrowstyle="->", color=PALETTE["blue"], lw=1.2),
    )
    ax2.annotate(
        f"Letter n=10: {l_lev[-1]:.3f}",
        xy=(10, l_lev[-1]),
        xytext=(6.5, 3.85),
        fontsize=9,
        fontweight="bold",
        color=PALETTE["amber"],
        arrowprops=dict(arrowstyle="->", color=PALETTE["amber"], lw=1.2),
    )
    ax2.legend(loc="center right")

    fig.suptitle(
        "Letter vs. Word N-Gram Scaling Across 702,392 Held-Out Test Positions",
        fontsize=13.5,
        fontweight="bold",
        color=PALETTE["navy"],
        y=1.01,
    )
    fig.tight_layout()
    out_path = FIGURES_DIR / "ngram_curves.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[fig] Saved {out_path}")


def plot_per_repo(diag: dict) -> None:
    rows = diag["per_repo"]
    repos = [r["repo"] for r in rows][::-1]
    accs = [r["top1_accuracy"] * 100 for r in rows][::-1]
    levs = [r["mean_levenshtein"] for r in rows][::-1]
    counts = [r["positions"] for r in rows][::-1]
    mean_acc = (
        sum(r["top1_accuracy"] * r["positions"] for r in rows)
        / max(1, sum(r["positions"] for r in rows))
        * 100
    )

    fig, ax = plt.subplots(figsize=(10.2, 5.4), dpi=300)
    y = np.arange(len(repos))
    colors = [PALETTE["emerald"] if a >= mean_acc else PALETTE["blue"] for a in accs]
    bars = ax.barh(y, accs, height=0.62, color=colors, edgecolor="none", alpha=0.92)

    ax.axvline(mean_acc, color=PALETTE["navy"], linestyle="--", lw=1.4, label=f"Corpus Mean ({mean_acc:.2f}%)")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{r}  (n={c:,})" for r, c in zip(repos, counts)], fontsize=9.5)
    ax.set_xlabel("Top-1 Next-Token Accuracy (%)")
    ax.set_title("Per-Repository Generalization (Word n=10 on Held-Out 30% Test Split)")
    ax.set_xlim(0, 88)
    ax.grid(True, axis="x", linestyle="--", alpha=0.6, color=PALETTE["grid"])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for bar, acc, lev in zip(bars, accs, levs):
        ax.text(
            bar.get_width() + 0.9,
            bar.get_y() + bar.get_height() / 2,
            f"{acc:.2f}%  (Lev {lev:.2f})",
            va="center",
            ha="left",
            fontsize=8.8,
            color=PALETTE["navy"],
            fontweight="medium",
        )

    ax.legend(loc="lower right")
    fig.tight_layout()
    out_path = FIGURES_DIR / "per_repo_accuracy.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[fig] Saved {out_path}")


def plot_token_categories(diag: dict) -> None:
    rows = diag["per_category"]
    cats = [r["category"] for r in rows][::-1]
    accs = [r["top1_accuracy"] * 100 for r in rows][::-1]
    levs = [r["mean_levenshtein"] for r in rows][::-1]
    shares = [r["share"] * 100 for r in rows][::-1]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8), dpi=300, gridspec_kw={"width_ratios": [1.5, 1.0]})
    y = np.arange(len(cats))
    cat_colors = [
        PALETTE["rose"],
        PALETTE["amber"],
        PALETTE["indigo"],
        PALETTE["teal"],
        PALETTE["blue"],
        PALETTE["emerald"],
    ]

    # Left: Top-1 Accuracy by token category
    bars1 = ax1.barh(y, accs, height=0.58, color=cat_colors, alpha=0.92)
    ax1.set_yticks(y)
    ax1.set_yticklabels(cats, fontsize=9.8)
    ax1.set_xlabel("Top-1 Accuracy (%)")
    ax1.set_title("Accuracy by Target Token Category")
    ax1.set_xlim(0, 108)
    ax1.grid(True, axis="x", linestyle="--", alpha=0.6, color=PALETTE["grid"])
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    for bar, acc, lev in zip(bars1, accs, levs):
        ax1.text(
            bar.get_width() + 1.2,
            bar.get_y() + bar.get_height() / 2,
            f"{acc:.1f}%  (Lev {lev:.2f})",
            va="center",
            ha="left",
            fontsize=8.8,
            color=PALETTE["navy"],
        )

    # Right: Share of test corpus
    bars2 = ax2.barh(y, shares, height=0.58, color=PALETTE["slate"], alpha=0.78)
    ax2.set_yticks(y)
    ax2.set_yticklabels([])
    ax2.set_xlabel("Share of Test Tokens (%)")
    ax2.set_title("Corpus Share (702,392 Positions)")
    ax2.set_xlim(0, max(shares) * 1.28)
    ax2.grid(True, axis="x", linestyle="--", alpha=0.6, color=PALETTE["grid"])
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    for bar, sh in zip(bars2, shares):
        ax2.text(
            bar.get_width() + 0.8,
            bar.get_y() + bar.get_height() / 2,
            f"{sh:.1f}%",
            va="center",
            ha="left",
            fontsize=9.0,
            color=PALETTE["navy"],
        )

    fig.suptitle(
        "Where N-Grams Succeed vs. Struggle: Structural Syntax vs. Open-Vocabulary Identifiers",
        fontsize=13,
        fontweight="bold",
        color=PALETTE["navy"],
        y=1.01,
    )
    fig.tight_layout()
    out_path = FIGURES_DIR / "token_category_breakdown.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[fig] Saved {out_path}")


def plot_ast_ablation() -> None:
    ab = json.loads((ARTIFACTS_DIR / "ablation_results.json").read_text(encoding="utf-8"))
    rows = ab["variants"]

    short_labels = {
        "word_n10": "Word n=10\n(Baseline)",
        "ast_v1": "AST v1\n(Naive ERROR,\ndepth 2..4)",
        "ast_v2": "AST v2\n(Prefix Probes,\ndepth 1..4)",
        "ast_v3a": "AST v3a\n(+Local Symbols,\nNo Filter)",
        "ast_v3b": "AST v3b\n(+Local Symbols,\nTargeted Filter)",
    }
    labels = [short_labels.get(r["variant"], r["label"]) for r in rows]
    accs = [r["top1_accuracy"] * 100 for r in rows]
    levs = [r["mean_levenshtein"] for r in rows]
    colors = [
        PALETTE["slate"],
        PALETTE["rose"],
        PALETTE["amber"],
        PALETTE["emerald"],
        PALETTE["blue"],
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.9), dpi=300)
    x = np.arange(len(labels))

    # Left: Top-1 Accuracy
    b1 = ax1.bar(x, accs, width=0.58, color=colors, alpha=0.93)
    ax1.axhline(accs[0], color=PALETTE["slate"], linestyle="--", lw=1.2, alpha=0.75)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.6)
    ax1.set_ylabel("Top-1 Accuracy (%)")
    ax1.set_title("Top-1 Accuracy (Higher is Better)")
    ax1.set_ylim(60.5, 65.4)
    ax1.grid(True, axis="y", linestyle="--", alpha=0.6, color=PALETTE["grid"])
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    for idx, (bar, val) in enumerate(zip(b1, accs)):
        delta = val - accs[0]
        delta_str = "" if idx == 0 else f"\n({delta:+.2f} pp)"
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.08,
            f"{val:.2f}%{delta_str}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold" if idx == 3 else "normal",
            color=PALETTE["emerald"] if idx == 3 else PALETTE["navy"],
            bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.85),
        )

    # Right: Mean Levenshtein
    b2 = ax2.bar(x, levs, width=0.58, color=colors, alpha=0.93)
    ax2.axhline(levs[0], color=PALETTE["slate"], linestyle="--", lw=1.2, alpha=0.75)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.6)
    ax2.set_ylabel("Mean Levenshtein Distance (chars)")
    ax2.set_title("Mean Edit Distance (Lower is Better)")
    ax2.set_ylim(2.10, 2.46)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.6, color=PALETTE["grid"])
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    for idx, (bar, val) in enumerate(zip(b2, levs)):
        delta = val - levs[0]
        delta_str = "" if idx == 0 else f"\n({delta:+.3f})"
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.008,
            f"{val:.3f}{delta_str}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold" if idx == 3 else "normal",
            color=PALETTE["emerald"] if idx == 3 else PALETTE["navy"],
            bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.85),
        )

    fig.suptitle(
        f"Controlled 5-Way AST Ablation Study ({ab['total_positions']:,} Strided Test Positions, stride={ab['stride']})",
        fontsize=13,
        fontweight="bold",
        color=PALETTE["navy"],
        y=1.01,
    )
    fig.tight_layout()
    out_path = FIGURES_DIR / "ast_ablation.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[fig] Saved {out_path}")


def main() -> int:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    configure_style()
    diag = compute_diagnostics()
    plot_ngram_curves()
    plot_per_repo(diag)
    plot_token_categories(diag)
    plot_ast_ablation()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
