"""Aggregate metrics comparison and surface structured test failure cases."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from _common import ensure_src_on_path, load_json, save_json

ensure_src_on_path()

from kannada_qa.metrics import compute_key_fact_match, detect_refusal
from kannada_qa.schema import load_jsonl
from kannada_qa.text_utils import compute_script_purity, has_repetition_loop


def extract_failures(
    split_file: Path,
    preds_jsonl: Path,
    min_purity: float = 0.88,
) -> List[Dict[str, Any]]:
    """Classify automated failure modes on a prediction file for README reporting."""
    examples = {ex.id: ex for ex in load_jsonl(split_file)}
    failures: List[Dict[str, Any]] = []

    with Path(preds_jsonl).open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            ex = examples[row["id"]]
            pred = row["prediction_kn"]
            pred_refusal = detect_refusal(pred)
            purity, _, _ = compute_script_purity(pred)
            kf_score = compute_key_fact_match(ex.key_facts, pred)

            tags: List[str] = []
            if not ex.is_answerable and not pred_refusal:
                tags.append("hallucination_on_unanswerable")
            elif ex.is_answerable and pred_refusal:
                tags.append("false_refusal")
            if purity < min_purity:
                tags.append("low_script_purity")
            if has_repetition_loop(pred):
                tags.append("repetition_loop")
            if ex.is_answerable and kf_score is not None and kf_score < 1.0:
                tags.append("key_fact_miss")

            if tags:
                failures.append(
                    {
                        "id": ex.id,
                        "mode": ex.mode,
                        "scheme": ex.scheme,
                        "refusal_type": ex.refusal_type,
                        "error_tags": tags,
                        "question_kn": ex.question_kn,
                        "gold_answer_kn": ex.answer_kn,
                        "prediction_kn": pred,
                        "script_purity": round(purity, 3),
                        "key_fact_match": kf_score,
                    }
                )
    return failures


def build_comparison_table(metric_files: Sequence[Path]) -> List[Dict[str, Any]]:
    """Summarize multiple eval JSONs into a single portfolio comparison table."""
    rows: List[Dict[str, Any]] = []
    for path in metric_files:
        m = load_json(path)
        ref = m["refusal"]
        rows.append(
            {
                "run_tag": m["run_tag"],
                "answerable_chrfpp": m.get("answerable_chrfpp"),
                "refusal_f1": ref["refusal_f1"],
                "hallucination_on_unanswerable_rate": ref["hallucination_on_unanswerable_rate"],
                "false_refusal_rate": ref["false_refusal_rate"],
                "script_purity_mean": m["script_purity"]["mean"],
                "key_fact_match_mean": (
                    m["key_fact_match"]["mean"] if m.get("key_fact_match") else None
                ),
                "avg_latency_ms": m.get("avg_latency_ms"),
            }
        )
    return rows


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze failures and compare eval runs.")
    parser.add_argument("--metrics", nargs="+", type=Path, required=True)
    parser.add_argument("--split-file", type=Path, default=None)
    parser.add_argument("--preds-file", type=Path, default=None)
    parser.add_argument(
        "--out-summary",
        type=Path,
        default=Path("results/metrics/comparison_summary.json"),
    )
    parser.add_argument(
        "--out-failures",
        type=Path,
        default=Path("results/metrics/failure_cases.json"),
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    table = build_comparison_table(args.metrics)
    save_json(args.out_summary, {"runs": table})
    print(f"Saved comparison summary ({len(table)} runs) -> {args.out_summary}")

    if args.split_file and args.preds_file:
        failures = extract_failures(args.split_file, args.preds_file)
        save_json(args.out_failures, {"count": len(failures), "failures": failures})
        print(f"Logged {len(failures)} automated failure cases -> {args.out_failures}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
