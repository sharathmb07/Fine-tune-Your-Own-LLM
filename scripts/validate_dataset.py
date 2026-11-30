"""Run all 7 data quality and anti-leakage checks on Kannada Q&A JSONL splits."""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from _common import ensure_src_on_path, save_json

ensure_src_on_path()

from kannada_qa.prompt_builder import build_messages, render_gemma3_prompt
from kannada_qa.schema import QAExample, load_jsonl
from kannada_qa.text_utils import (
    REPLACEMENT_CHAR,
    compute_script_purity,
    extract_numbers,
    jaccard_similarity,
    normalize_kannada_digits,
)


@dataclass
class ValidationReport:
    """Structured result across all dataset quality gates."""

    total_records: int
    split_counts: Dict[str, int] = field(default_factory=dict)
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    max_tokens_observed: Optional[int] = None

    @property
    def passed(self) -> bool:
        return len(self.errors) == 0


def _collect_records(paths: Sequence[Path]) -> List[QAExample]:
    records: List[QAExample] = []
    for path in paths:
        records.extend(load_jsonl(path))
    return records


def _check_cross_split_leakage(
    records: Sequence[QAExample],
    max_jaccard: float,
    errors: List[str],
) -> None:
    """Prevent passage_group_id and near-duplicate question leakage across splits."""
    groups_by_split: Dict[str, set] = defaultdict(set)
    questions_by_split: Dict[str, List[QAExample]] = defaultdict(list)

    for rec in records:
        questions_by_split[rec.split].append(rec)
        if rec.passage_group_id:
            groups_by_split[rec.split].add(rec.passage_group_id)

    split_pairs = [("train", "val"), ("train", "test"), ("val", "test")]
    for left, right in split_pairs:
        shared_groups = sorted(groups_by_split[left] & groups_by_split[right])
        if shared_groups:
            errors.append(
                f"passage_group_id leakage between {left} and {right}: {shared_groups[:5]}"
            )

        for q_left in questions_by_split[left]:
            for q_right in questions_by_split[right]:
                sim = jaccard_similarity(q_left.question_kn, q_right.question_kn, n=5)
                if sim >= max_jaccard:
                    errors.append(
                        f"Near-duplicate question across {left}/{right} "
                        f"({q_left.id} vs {q_right.id}, 5-gram Jaccard={sim:.2f})"
                    )


def validate_records(
    records: Sequence[QAExample],
    min_purity: float = 0.88,
    max_jaccard: float = 0.70,
    max_tokens: int = 1280,
    tokenizer: Optional[Any] = None,
) -> ValidationReport:
    """Execute all 7 quality gates over a list of QAExample records."""
    report = ValidationReport(total_records=len(records))
    seen_ids: Dict[str, str] = {}
    split_counts: Dict[str, int] = defaultdict(int)
    max_tok_len = 0

    for rec in records:
        split_counts[rec.split] += 1

        # Gate 1: Unique IDs & schema constraints (also verifies Gate 5 refusal prefix rules).
        if rec.id in seen_ids:
            report.errors.append(f"Duplicate record id {rec.id!r}")
        seen_ids[rec.id] = rec.split

        schema_errs = rec.validate()
        for err in schema_errs:
            report.errors.append(f"[{rec.id}] schema: {err}")

        # Gate 2: Broken replacement chars.
        for field_name, value in (
            ("context_kn", rec.context_kn or ""),
            ("question_kn", rec.question_kn),
            ("answer_kn", rec.answer_kn),
        ):
            if REPLACEMENT_CHAR in value:
                report.errors.append(f"[{rec.id}] replacement character found in {field_name}")

        # Gate 3: Kannada script purity.
        for field_name, value in (
            ("question_kn", rec.question_kn),
            ("answer_kn", rec.answer_kn),
        ):
            purity, _, total_alpha = compute_script_purity(value)
            if total_alpha == 0 or purity < min_purity:
                report.errors.append(
                    f"[{rec.id}] {field_name} script purity={purity:.2f} < {min_purity:.2f}"
                )

        if rec.context_kn:
            ctx_purity, _, ctx_alpha = compute_script_purity(rec.context_kn)
            if ctx_alpha == 0 or ctx_purity < min_purity:
                report.errors.append(
                    f"[{rec.id}] context_kn script purity={ctx_purity:.2f} < {min_purity:.2f}"
                )

        # Gate 6: Grounded numeric key-fact integrity.
        if rec.mode == "grounded_qa" and rec.is_answerable and rec.context_kn and rec.key_facts:
            norm_ctx = normalize_kannada_digits(rec.context_kn).lower()
            for fact in rec.key_facts:
                for num in extract_numbers(fact):
                    if num not in norm_ctx:
                        report.errors.append(
                            f"[{rec.id}] key_fact number {num!r} missing from context_kn"
                        )

        # Gate 7: Optional token length budget check.
        if tokenizer is not None:
            messages = build_messages(rec, num_shots=0, include_target=True)
            rendered = render_gemma3_prompt(messages, add_generation_prompt=False)
            text_tok = getattr(tokenizer, "tokenizer", tokenizer)
            tok_len = len(text_tok.encode(rendered, add_special_tokens=True))
            max_tok_len = max(max_tok_len, tok_len)
            if tok_len > max_tokens:
                report.errors.append(
                    f"[{rec.id}] formatted length {tok_len} exceeds max_tokens={max_tokens}"
                )

    # Gate 4: Cross-split group & question leakage.
    _check_cross_split_leakage(records, max_jaccard=max_jaccard, errors=report.errors)

    report.split_counts = dict(split_counts)
    if tokenizer is not None:
        report.max_tokens_observed = max_tok_len
    return report


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate Kannada Q&A dataset JSONL files.")
    parser.add_argument(
        "--input",
        nargs="+",
        type=Path,
        required=True,
        help="One or more JSONL split files to validate together.",
    )
    parser.add_argument("--min-purity", type=float, default=0.88)
    parser.add_argument("--max-jaccard", type=float, default=0.70)
    parser.add_argument("--max-tokens", type=int, default=1280)
    parser.add_argument(
        "--tokenizer-model",
        type=str,
        default=None,
        help="Optional HF model ID for token length validation (e.g., google/gemma-3-4b-it).",
    )
    parser.add_argument("--report-out", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    tokenizer = None
    if args.tokenizer_model:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_model)

    records = _collect_records(args.input)
    report = validate_records(
        records,
        min_purity=args.min_purity,
        max_jaccard=args.max_jaccard,
        max_tokens=args.max_tokens,
        tokenizer=tokenizer,
    )

    print(f"Validated {report.total_records} records across splits: {report.split_counts}")
    if report.max_tokens_observed is not None:
        print(f"Max observed sequence length: {report.max_tokens_observed} tokens")
    if args.report_out:
        save_json(
            args.report_out,
            {
                "passed": report.passed,
                "total_records": report.total_records,
                "split_counts": report.split_counts,
                "max_tokens_observed": report.max_tokens_observed,
                "errors": report.errors,
                "warnings": report.warnings,
            },
        )

    if not report.passed:
        print(f"FAILED with {len(report.errors)} errors:", file=sys.stderr)
        for err in report.errors[:25]:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print("PASSED all dataset quality gates.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
