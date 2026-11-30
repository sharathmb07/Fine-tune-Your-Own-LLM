"""Generate publication-ready PNG figures from logged evaluation JSON files."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Sequence

from _common import ensure_src_on_path, load_json

ensure_src_on_path()


def _require_matplotlib():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError("matplotlib is required (`pip install matplotlib`).") from exc
    return plt


def plot_tokenizer_fertility(json_path: Path, out_path: Path) -> None:
    plt = _require_matplotlib()
    data = load_json(json_path)["models"]
    labels = [row["model_id"].split("/")[-1] for row in data]
    values = [row["tokens_per_word"] for row in data]

    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(labels, values)
    ax.set_ylabel("Tokens per Kannada Word (Lower = Better)")
    ax.set_title("Kannada Tokenizer Fertility Across 2B-4B Candidates")
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.03, f"{val:.2f}", ha="center")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_comparison(summary_json: Path, out_path: Path) -> None:
    plt = _require_matplotlib()
    runs = load_json(summary_json)["runs"]
    labels = [r["run_tag"] for r in runs]
    refusal_f1 = [r["refusal_f1"] * 100 for r in runs]
    halluc = [r["hallucination_on_unanswerable_rate"] * 100 for r in runs]
    frr = [r["false_refusal_rate"] * 100 for r in runs]

    x = list(range(len(labels)))
    width = 0.25
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar([i - width for i in x], refusal_f1, width, label="Refusal F1 (%) ↑")
    ax.bar(x, halluc, width, label="Hallucination on Unans (%) ↓")
    ax.bar([i + width for i in x], frr, width, label="False Refusal Rate (%) ↓")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("Baseline vs. QLoRA Abstention Performance")
    ax.legend()
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_refusal_breakdown(metrics_json: Path, out_path: Path) -> None:
    plt = _require_matplotlib()
    by_type = load_json(metrics_json)["refusal"]["by_refusal_type"]
    labels = list(by_type.keys())
    recalls = [
        (by_type[k]["recall"] * 100 if by_type[k]["recall"] is not None else 0.0)
        for k in labels
    ]

    fig, ax = plt.subplots(figsize=(7.5, 4))
    bars = ax.bar(labels, recalls)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Refusal Recall (%)")
    ax.set_title("Abstention Recall by Out-of-Scope / Unanswerable Category")
    ax.tick_params(axis="x", rotation=15)
    for bar, val in zip(bars, recalls):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 2, f"{val:.1f}%", ha="center")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate evaluation charts from JSON metrics.")
    parser.add_argument("--tokenizer-json", type=Path, default=None)
    parser.add_argument("--comparison-json", type=Path, default=None)
    parser.add_argument("--winner-metrics-json", type=Path, default=None)
    parser.add_argument("--plots-dir", type=Path, default=Path("results/plots"))
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.tokenizer_json:
        plot_tokenizer_fertility(args.tokenizer_json, args.plots_dir / "tokenizer_fertility.png")
    if args.comparison_json:
        plot_comparison(args.comparison_json, args.plots_dir / "baseline_vs_finetuned.png")
    if args.winner_metrics_json:
        plot_refusal_breakdown(args.winner_metrics_json, args.plots_dir / "refusal_breakdown.png")
    print(f"Generated plots under {args.plots_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
