"""Deterministic evaluation script for 0-shot, 3-shot, and QLoRA checkpoints."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from _common import ensure_src_on_path, save_json

ensure_src_on_path()

from kannada_qa.metrics import evaluate_predictions
from kannada_qa.prompt_builder import apply_chat_template_safe, build_messages
from kannada_qa.schema import QAExample, load_jsonl
from kannada_qa.text_utils import normalize_nfc


def _load_model_and_tokenizer(
    model_name: str,
    adapter_path: Optional[str],
    max_seq_length: int,
) -> Tuple[Any, Any]:
    """Load base model + optional LoRA adapter using Unsloth FastModel."""
    from unsloth import FastModel
    from unsloth.chat_templates import get_chat_template

    target_model = adapter_path or model_name
    model, tokenizer = FastModel.from_pretrained(
        model_name=target_model,
        max_seq_length=max_seq_length,
        load_in_4bit=True,
    )
    tokenizer = get_chat_template(tokenizer, chat_template="gemma-3")
    FastModel.for_inference(model)
    return model, tokenizer


def run_inference(
    examples: Sequence[QAExample],
    model: Any,
    tokenizer: Any,
    num_shots: int,
    max_new_tokens: int,
    repetition_penalty: float,
) -> List[Dict[str, Any]]:
    """Run greedy deterministic generation over all examples and record latencies."""
    import torch

    text_tok = getattr(tokenizer, "tokenizer", tokenizer)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows: List[Dict[str, Any]] = []

    for ex in examples:
        messages = build_messages(ex, num_shots=num_shots, include_target=False)
        prompt_text = apply_chat_template_safe(tokenizer, messages, add_generation_prompt=True)
        inputs = text_tok(prompt_text, return_tensors="pt").to(device)
        prompt_len = inputs["input_ids"].shape[-1]

        t0 = time.perf_counter()
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                repetition_penalty=repetition_penalty,
                use_cache=True,
            )
        latency_ms = (time.perf_counter() - t0) * 1000.0

        generated_ids = outputs[0][prompt_len:]
        pred_text = normalize_nfc(text_tok.decode(generated_ids, skip_special_tokens=True))
        rows.append(
            {
                "id": ex.id,
                "mode": ex.mode,
                "scheme": ex.scheme,
                "is_answerable": ex.is_answerable,
                "refusal_type": ex.refusal_type,
                "gold_answer_kn": ex.answer_kn,
                "prediction_kn": pred_text,
                "tokens_generated": int(generated_ids.shape[-1]),
                "latency_ms": round(latency_ms, 2),
            }
        )
    return rows


def _load_saved_predictions(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _save_predictions(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate baseline or LoRA model on a split.")
    parser.add_argument("--split-file", type=Path, required=True)
    parser.add_argument("--run-tag", type=str, required=True)
    parser.add_argument("--model-name", type=str, default="unsloth/gemma-3-4b-it-unsloth-bnb-4bit")
    parser.add_argument("--adapter-path", type=str, default=None)
    parser.add_argument("--num-shots", type=int, default=0)
    parser.add_argument("--max-seq-length", type=int, default=1536)
    parser.add_argument("--max-new-tokens", type=int, default=192)
    parser.add_argument("--repetition-penalty", type=float, default=1.05)
    parser.add_argument(
        "--from-preds",
        type=Path,
        default=None,
        help="Re-score existing prediction JSONL offline without running GPU inference.",
    )
    parser.add_argument("--skip-chrf", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    examples = load_jsonl(args.split_file)
    preds_path = args.output_dir / "preds" / f"{args.run_tag}.jsonl"
    metrics_path = args.output_dir / "metrics" / f"{args.run_tag}.json"

    if args.from_preds is not None:
        pred_rows = _load_saved_predictions(args.from_preds)
    else:
        model, tokenizer = _load_model_and_tokenizer(
            model_name=args.model_name,
            adapter_path=args.adapter_path,
            max_seq_length=args.max_seq_length,
        )
        pred_rows = run_inference(
            examples=examples,
            model=model,
            tokenizer=tokenizer,
            num_shots=args.num_shots,
            max_new_tokens=args.max_new_tokens,
            repetition_penalty=args.repetition_penalty,
        )
        _save_predictions(preds_path, pred_rows)

    pred_by_id = {row["id"]: row["prediction_kn"] for row in pred_rows}
    ordered_preds = [pred_by_id[ex.id] for ex in examples]
    summary = evaluate_predictions(examples, ordered_preds, include_chrf=not args.skip_chrf)

    latencies = [row["latency_ms"] for row in pred_rows if "latency_ms" in row]
    summary["run_tag"] = args.run_tag
    summary["num_shots"] = args.num_shots
    summary["model_name"] = args.model_name
    summary["adapter_path"] = args.adapter_path
    summary["avg_latency_ms"] = (sum(latencies) / len(latencies)) if latencies else None

    save_json(metrics_path, summary)
    print(f"Saved metrics to {metrics_path}")
    print(
        f"Refusal F1={summary['refusal']['refusal_f1']:.3f} | "
        f"Hallucination(Unans)={summary['refusal']['hallucination_on_unanswerable_rate']:.3f} | "
        f"FRR={summary['refusal']['false_refusal_rate']:.3f} | "
        f"chrF++={summary['answerable_chrfpp']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
