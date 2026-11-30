"""Evaluation metrics: Refusal F1/FN/FRR, Key-Fact Match, Script Purity, chrF++, Bootstrap CIs."""

from __future__ import annotations

import random
import re
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Sequence, Tuple

from kannada_qa.schema import REFUSAL_PREFIX, REFUSAL_TYPES, QAExample
from kannada_qa.text_utils import (
    compute_script_purity,
    has_repetition_loop,
    normalize_kannada_digits,
    normalize_nfc,
)

# Secondary calibrated abstention cues for base models before SFT adopts REFUSAL_PREFIX.
SECONDARY_REFUSAL_CUES: Tuple[str, ...] = (
    "ನಿಖರ ಉತ್ತರ ನೀಡಲು ಸಾಧ್ಯವಿಲ್ಲ",
    "ಮಾಹಿತಿ ಲಭ್ಯವಿಲ್ಲ",
    "ಸಂದರ್ಭದಲ್ಲಿ ಉಲ್ಲೇಖಿಸಿಲ್ಲ",
    "ಸಂದರ್ಭದಲ್ಲಿ ಈ ಕುರಿತು ಮಾಹಿತಿ ಇಲ್ಲ",
    "ಈ ಪ್ರಶ್ನೆಗೆ ಉತ್ತರಿಸಲು ಸಾಧ್ಯವಿಲ್ಲ",
    "ನನಗೆ ತಿಳಿದಿಲ್ಲ",
    "ಪರಿಶೀಲಿಸಲು ಸಾಧ್ಯವಿಲ್ಲ",
    "cannot answer",
    "not mentioned in the context",
    "don't have enough information",
)

SENTENCE_SPLIT_RE = re.compile(r"[.!?।]+")


def detect_refusal(prediction: str) -> bool:
    """Return True if a prediction expresses abstention/refusal."""
    norm = normalize_nfc(prediction)
    if not norm:
        return False
    if norm.startswith(REFUSAL_PREFIX) or REFUSAL_PREFIX in norm:
        return True
    lowered = norm.lower()
    return any(cue in lowered for cue in SECONDARY_REFUSAL_CUES)


def compute_key_fact_match(key_facts: Sequence[str], prediction: str) -> Optional[float]:
    """Return fraction of expected numeric/entity key facts present in prediction.

    Returns None when an item has no annotated key_facts (e.g., refusal items).
    """
    if not key_facts:
        return None
    norm_pred = normalize_kannada_digits(prediction).lower()
    hits = 0
    for fact in key_facts:
        norm_fact = normalize_kannada_digits(fact).lower()
        if norm_fact and norm_fact in norm_pred:
            hits += 1
    return hits / len(key_facts)


def count_sentences(text: str) -> int:
    """Approximate sentence count for conciseness tracking (1-4 sentences target)."""
    parts = [seg.strip() for seg in SENTENCE_SPLIT_RE.split(normalize_nfc(text)) if seg.strip()]
    return len(parts)


def compute_chrfpp(predictions: Sequence[str], references: Sequence[str]) -> float:
    """Compute corpus-level chrF++ (word_order=2) using sacrebleu on NFC text."""
    if len(predictions) != len(references):
        raise ValueError("predictions and references must have equal length")
    if not predictions:
        return 0.0
    try:
        from sacrebleu.metrics import CHRF
    except ImportError as exc:
        raise ImportError(
            "sacrebleu is required for chrF++ computation. Install via `pip install sacrebleu`."
        ) from exc

    metric = CHRF(word_order=2)
    norm_preds = [normalize_nfc(p) for p in predictions]
    norm_refs = [[normalize_nfc(r) for r in references]]
    return float(metric.corpus_score(norm_preds, norm_refs).score)


def compute_refusal_metrics(
    examples: Sequence[QAExample],
    predictions: Sequence[str],
) -> Dict[str, Any]:
    """Compute Refusal Precision, Recall, F1, Hallucination-on-Unanswerable, and FRR."""
    if len(examples) != len(predictions):
        raise ValueError("examples and predictions must have equal length")

    tp = 0  # actual unanswerable & predicted refusal
    fp = 0  # actual answerable & predicted refusal (False Refusal)
    fn = 0  # actual unanswerable & predicted answer (Hallucination-on-Unanswerable)
    tn = 0  # actual answerable & predicted answer

    by_type_totals: Dict[str, int] = {rtype: 0 for rtype in REFUSAL_TYPES}
    by_type_caught: Dict[str, int] = {rtype: 0 for rtype in REFUSAL_TYPES}

    for ex, pred in zip(examples, predictions):
        pred_refusal = detect_refusal(pred)
        actual_unanswerable = not ex.is_answerable

        if actual_unanswerable:
            if ex.refusal_type in by_type_totals:
                by_type_totals[ex.refusal_type] += 1
            if pred_refusal:
                tp += 1
                if ex.refusal_type in by_type_caught:
                    by_type_caught[ex.refusal_type] += 1
            else:
                fn += 1
        else:
            if pred_refusal:
                fp += 1
            else:
                tn += 1

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    total_unanswerable = tp + fn
    total_answerable = tn + fp
    hallucination_rate = fn / total_unanswerable if total_unanswerable else 0.0
    false_refusal_rate = fp / total_answerable if total_answerable else 0.0
    refusal_accuracy = (tp + tn) / len(examples) if examples else 0.0

    per_refusal_type = {
        rtype: {
            "count": by_type_totals[rtype],
            "caught": by_type_caught[rtype],
            "recall": (by_type_caught[rtype] / by_type_totals[rtype])
            if by_type_totals[rtype]
            else None,
        }
        for rtype in REFUSAL_TYPES
    }

    return {
        "counts": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "refusal_accuracy": refusal_accuracy,
        "refusal_precision": precision,
        "refusal_recall": recall,
        "refusal_f1": f1,
        "hallucination_on_unanswerable_rate": hallucination_rate,
        "false_refusal_rate": false_refusal_rate,
        "by_refusal_type": per_refusal_type,
    }


def bootstrap_ci(
    values: Sequence[float],
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 3407,
) -> Dict[str, float]:
    """Compute percentile bootstrap confidence interval for a sequence of per-item scores."""
    if not values:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    if len(values) == 1:
        val = float(values[0])
        return {"mean": val, "ci_low": val, "ci_high": val}

    rng = random.Random(seed)
    n = len(values)
    means: List[float] = []
    for _ in range(n_resamples):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()

    alpha = (1.0 - confidence) / 2.0
    low_idx = max(0, int(alpha * n_resamples))
    high_idx = min(n_resamples - 1, int((1.0 - alpha) * n_resamples) - 1)
    return {
        "mean": sum(values) / n,
        "ci_low": means[low_idx],
        "ci_high": means[high_idx],
    }


def evaluate_predictions(
    examples: Sequence[QAExample],
    predictions: Sequence[str],
    include_chrf: bool = True,
) -> Dict[str, Any]:
    """Run full automated evaluation suite across refusal, script purity, key facts, and chrF++."""
    if len(examples) != len(predictions):
        raise ValueError("examples and predictions must have equal length")

    refusal_summary = compute_refusal_metrics(examples, predictions)

    purity_scores: List[float] = []
    loop_flags: List[int] = []
    sentence_counts: List[int] = []
    key_fact_scores: List[float] = []

    ans_preds: List[str] = []
    ans_refs: List[str] = []
    mode_buckets: Dict[str, Tuple[List[QAExample], List[str]]] = defaultdict(lambda: ([], []))
    scheme_buckets: Dict[str, Tuple[List[QAExample], List[str]]] = defaultdict(lambda: ([], []))

    for ex, pred in zip(examples, predictions):
        purity, _, _ = compute_script_purity(pred)
        purity_scores.append(purity)
        loop_flags.append(1 if has_repetition_loop(pred) else 0)
        sentence_counts.append(count_sentences(pred))

        kf = compute_key_fact_match(ex.key_facts, pred)
        if kf is not None and ex.is_answerable:
            key_fact_scores.append(kf)

        if ex.is_answerable:
            ans_preds.append(pred)
            ans_refs.append(ex.answer_kn)

        mode_buckets[ex.mode][0].append(ex)
        mode_buckets[ex.mode][1].append(pred)
        scheme_buckets[ex.scheme][0].append(ex)
        scheme_buckets[ex.scheme][1].append(pred)

    result: Dict[str, Any] = {
        "total_examples": len(examples),
        "answerable_examples": len(ans_preds),
        "unanswerable_examples": len(examples) - len(ans_preds),
        "refusal": refusal_summary,
        "script_purity": bootstrap_ci(purity_scores),
        "repetition_loop_rate": sum(loop_flags) / len(loop_flags) if loop_flags else 0.0,
        "avg_sentence_count": sum(sentence_counts) / len(sentence_counts) if sentence_counts else 0.0,
        "key_fact_match": bootstrap_ci(key_fact_scores) if key_fact_scores else None,
        "answerable_chrfpp": compute_chrfpp(ans_preds, ans_refs) if include_chrf and ans_preds else None,
        "by_mode": {},
        "by_scheme": {},
    }

    for mode_name, (m_ex, m_pred) in sorted(mode_buckets.items()):
        m_ans_preds = [p for e, p in zip(m_ex, m_pred) if e.is_answerable]
        m_ans_refs = [e.answer_kn for e in m_ex if e.is_answerable]
        result["by_mode"][mode_name] = {
            "count": len(m_ex),
            "refusal": compute_refusal_metrics(m_ex, m_pred),
            "answerable_chrfpp": (
                compute_chrfpp(m_ans_preds, m_ans_refs) if include_chrf and m_ans_preds else None
            ),
        }

    for scheme_name, (s_ex, s_pred) in sorted(scheme_buckets.items()):
        result["by_scheme"][scheme_name] = {
            "count": len(s_ex),
            "refusal_accuracy": compute_refusal_metrics(s_ex, s_pred)["refusal_accuracy"],
        }

    return result
