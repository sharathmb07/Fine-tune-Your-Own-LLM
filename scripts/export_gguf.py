"""Merge LoRA adapter and export Q4_K_M GGUF for portable CPU/local serving."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Sequence


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export fine-tuned QLoRA adapter to GGUF.")
    parser.add_argument("--adapter-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/gguf"))
    parser.add_argument("--quantization", type=str, default="q4_k_m")
    parser.add_argument("--max-seq-length", type=int, default=1536)
    parser.add_argument("--push-to-hub", type=str, default=None, help="Optional HF repo ID.")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    from unsloth import FastModel

    model, tokenizer = FastModel.from_pretrained(
        model_name=str(args.adapter_dir),
        max_seq_length=args.max_seq_length,
        load_in_4bit=True,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained_gguf(
        str(args.out_dir),
        tokenizer,
        quantization_method=args.quantization,
    )
    print(f"Exported {args.quantization} GGUF to {args.out_dir}")

    if args.push_to_hub:
        model.push_to_hub_gguf(
            args.push_to_hub,
            tokenizer,
            quantization_method=args.quantization,
        )
        print(f"Pushed GGUF to Hugging Face Hub: {args.push_to_hub}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
