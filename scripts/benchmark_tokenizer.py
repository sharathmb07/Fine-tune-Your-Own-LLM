"""Measure Kannada tokenizer fertility across candidate 2B-4B base models."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from _common import ensure_src_on_path, save_json

ensure_src_on_path()

from kannada_qa.prompt_builder import build_messages, render_gemma3_prompt
from kannada_qa.schema import load_jsonl


def benchmark_tokenizers(
    model_ids: Sequence[str],
    jsonl_path: Path,
) -> Dict[str, Any]:
    """Compute tokens/word, tokens/char, and length percentiles for each tokenizer."""
    from transformers import AutoTokenizer

    records = load_jsonl(jsonl_path)
    if not records:
        raise ValueError(f"No records found in {jsonl_path}")

    raw_texts = [
        " ".join(
            part for part in (rec.context_kn or "", rec.question_kn, rec.answer_kn) if part
        )
        for rec in records
    ]
    total_words = sum(len(t.split()) for t in raw_texts)
    total_chars = sum(len(t) for t in raw_texts)

    formatted_prompts = [
        render_gemma3_prompt(build_messages(rec, num_shots=0, include_target=True))
        for rec in records
    ]

    results: List[Dict[str, Any]] = []
    for model_id in model_ids:
        tok = AutoTokenizer.from_pretrained(model_id)
        text_tok = getattr(tok, "tokenizer", tok)

        raw_token_counts = [
            len(text_tok.encode(text, add_special_tokens=False)) for text in raw_texts
        ]
        prompt_token_counts = sorted(
            len(text_tok.encode(prompt, add_special_tokens=True)) for prompt in formatted_prompts
        )
        total_tokens = sum(raw_token_counts)
        p95_idx = min(len(prompt_token_counts) - 1, int(0.95 * len(prompt_token_counts)))

        results.append(
            {
                "model_id": model_id,
                "vocab_size": len(text_tok),
                "tokens_per_word": total_tokens / total_words if total_words else 0.0,
                "tokens_per_char": total_tokens / total_chars if total_chars else 0.0,
                "prompt_tokens_mean": sum(prompt_token_counts) / len(prompt_token_counts),
                "prompt_tokens_p95": prompt_token_counts[p95_idx],
                "prompt_tokens_max": prompt_token_counts[-1],
            }
        )

    return {
        "dataset": str(jsonl_path),
        "num_records": len(records),
        "total_words": total_words,
        "models": results,
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark Kannada tokenizer fertility.")
    parser.add_argument("--input", type=Path, required=True, help="Validation or dev JSONL path.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=[
            "google/gemma-3-4b-it",
            "google/gemma-2-2b-it",
            "Qwen/Qwen2.5-3B-Instruct",
        ],
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/metrics/tokenizer_fertility.json"),
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    summary = benchmark_tokenizers(args.models, args.input)
    save_json(args.output, summary)
    for row in summary["models"]:
        print(
            f"{row['model_id']}: {row['tokens_per_word']:.3f} tok/word | "
            f"p95={row['prompt_tokens_p95']} | max={row['prompt_tokens_max']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
